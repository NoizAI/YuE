"""R10 blind-spot-free evaluation of frozen Base + Guard-v8 (N1/Bo4) and R9-A + Guard-v8."""
import argparse
import time
from pathlib import Path
from statistics import fmean, median

from r10_common import (
    PROMPTS,
    R9_A_CKPT,
    RUNS,
    Progress,
    abc_meter,
    aesthetic_bo_score_v10,
    bar_density,
    bpm_1x_err_pct,
    bpm_1x_matches,
    bpm_matches,
    has_consec_interlude,
    has_midsong_intro,
    is_lyric_feasible,
    is_natural_end,
    meter_matches,
    missing_sung_sections,
    note_syl_ratio,
    parse_prompt_meter,
    read,
    save,
    utc,
    with_independent_seeds,
)
from r10_decode import symbolic_batch_v10
from r6_eval_run import REDIRECTS, coverage_report
from r7_eval_v6 import t4_render_audio
import r5_eval_run as ev


def enrich_row_v10(p, r, arm, k=0):
    info = ev.fields(dict(p, group=ev.cohort(p["id"])))
    metrics = ev.audit(p, r)
    valid = bool(r.get("abc_valid"))
    abc = r.get("stripped_abc") or ""
    style = p.get("style") or ""
    lyrics = p.get("lyrics") or ""
    vq = ev.vocal_quality(abc) if valid else {}
    bars, sung, pct = bar_density(abc) if valid else (0, 0, 0.0)
    rat = note_syl_ratio(lyrics, abc) if valid else 0.0
    gm = abc_meter(abc) if valid else None
    pm = parse_prompt_meter(style)
    row = {
        **info,
        **r,
        **metrics,
        "max_consec_sung_rest": vq.get("max_consec_sung_rest"),
        "vocal_total_bars": bars,
        "vocal_sung_bars": sung,
        "vocal_sung_pct": pct,
        "note_syl_ratio": round(rat, 3),
        "lyric_feasible": is_lyric_feasible(p),
        "has_midsong_intro": has_midsong_intro(abc) if valid else False,
        "has_consec_interlude": has_consec_interlude(abc) if valid else False,
        "missing_sung_sections": missing_sung_sections(lyrics, abc) if valid else True,
        "meter_match": meter_matches(style, abc) if valid else False,
        "bad_24": bool(valid and gm == "2/4" and pm != "2/4"),
        "bpm_1x_match": bpm_1x_matches(style, abc) if valid else False,
        "bpm_match": bpm_matches(style, abc) if valid else False,
        "bpm_1x_err_pct": bpm_1x_err_pct(style, abc) if valid else None,
        "key_change_error": "key-change" in str(r.get("error") or "").lower(),
        "natural_end": is_natural_end(r),
        "draw_k": k,
        "arm": arm,
    }
    row["aesthetic_bo_score_v10"] = aesthetic_bo_score_v10(p, row)
    return row


def symbolic_summary_v10(generated):
    m = ev.symbolic_metrics(generated)
    good = [r for r in generated if r["abc_valid"]]
    bpm_errs = [r["bpm_1x_err_pct"] for r in good if r.get("bpm_1x_err_pct") is not None]
    feas = [r for r in good if r.get("lyric_feasible")]
    m.update(
        vocal_sung_pct=fmean(r["vocal_sung_pct"] for r in good) if good else None,
        midsong_intro_count=sum(bool(r.get("has_midsong_intro")) for r in good),
        consec_interlude_count=sum(bool(r.get("has_consec_interlude")) for r in good),
        missing_section_count=sum(bool(r.get("missing_sung_sections")) for r in good),
        meter_match_rate=fmean(bool(r.get("meter_match")) for r in good) if good else 0.0,
        bad_24_count=sum(bool(r.get("bad_24")) for r in good),
        bpm_1x_match_rate=fmean(bool(r.get("bpm_1x_match")) for r in good) if good else 0.0,
        bpm_match_rate=fmean(bool(r.get("bpm_match")) for r in good) if good else 0.0,
        median_bpm_1x_err_pct=median(bpm_errs) if bpm_errs else None,
        mean_note_syl_ratio=fmean(r["note_syl_ratio"] for r in good) if good else None,
        note_starved_feasible_count=sum((r.get("note_syl_ratio") or 0.0) < 0.85 for r in feas),
        key_change_error_count=sum(bool(r.get("key_change_error")) for r in generated),
        outro_delays=sum(int(r.get("outro_delays") or 0) for r in generated),
        meter_locked_count=sum(bool(r.get("meter_locked")) for r in generated),
        independent_seeds=True,
    )
    m.update({k: sum(r.get(k, 0) for r in generated) for k in REDIRECTS})
    return m


def run(args):
    import torch

    if torch.cuda.device_count() != 1:
        raise RuntimeError("requires one visible GPU")
    panel = with_independent_seeds(read(PROMPTS))
    main_prompts = [p for p in panel if not p["is_pair"]]
    assert len(main_prompts) == 24
    assert len({p["seed"] for p in main_prompts}) == 24, "expected 24 distinct independent seeds"

    if args.mode == "n1":
        arm, dec_mode, n_draws, ckpt = "Base-Guard-v8-N1-T4", "base_guard_v8", 1, None
    elif args.mode == "bo4":
        arm, dec_mode, n_draws, ckpt = "Base-Guard-v8-Bo4-T4", "base_guard_v8", 4, None
    else:
        arm, dec_mode, n_draws, ckpt = "R9-A-v8-N1-T4", "prompt_guard_v8", 1, args.r9a_ckpt

    out = args.out_root / arm
    out.mkdir(parents=True, exist_ok=True)

    t0 = time.monotonic()
    if ckpt is None:
        model = ev.dp.base_model().requires_grad_(False)
    else:
        from peft import PeftModel
        model = ev.dp.merge(PeftModel.from_pretrained(ev.dp.base_model(), str(ckpt), local_files_only=True).eval())

    jobs = [(p, k, dict(p, seed=p["seed"] + 1000 * k)) for p in main_prompts for k in range(n_draws)]
    progress = Progress("stage1", len(jobs), "draws", path=out / "progress.json")
    draws_by_id = {p["id"]: [] for p in main_prompts}
    cursor = 0
    while cursor < len(jobs):
        chunk = jobs[cursor:cursor + 12]
        rows_out = symbolic_batch_v10(
            model,
            [jp for _, _, jp in chunk],
            dec_mode,
            progress,
            use_section_guard=True,
            fuse_projections=True,
            track_nll=True,
        )
        for (p, k, _), rr in zip(chunk, rows_out):
            draws_by_id[p["id"]].append(enrich_row_v10(p, rr, arm, k))
        cursor += len(rows_out)
        progress.update(cursor)
    stage1_s = round(time.monotonic() - t0, 1)
    del model
    ev.release_cuda()

    if n_draws > 1:
        save(out / "all_bo4_draws.json", draws_by_id)
    selected = [min(draws_by_id[p["id"]], key=lambda r: r["aesthetic_bo_score_v10"]) for p in main_prompts]
    save(out / f"{arm}.json", selected)

    renders = t4_render_audio(out, panel, selected)
    ev.release_cuda()
    raw, clean = ev.transcribe(out, panel, renders)
    save(out / "lyric_clean_flat.json", clean)
    cov, grp = coverage_report(panel, selected, raw, clean)
    flacs = sum(r["rendered"] for r in renders)
    status = "ok" if flacs == 12 else "partial"
    res = dict(
        status=status,
        utc=utc(),
        arm=arm,
        mode=args.mode,
        guard="v8",
        independent_seeds=True,
        zero_training=(ckpt is None),
        stage1_s=stage1_s,
        symbolic={arm: symbolic_summary_v10(selected)},
        audio={arm: ev.summary(renders, "audio")},
        T4={arm: ev.summary(renders, "t4")},
        flacs=flacs,
        lyric_clean=ev.lyric_means(clean),
        coverage=cov,
        coverage_summary=grp,
    )
    save(out / "summary.json", res)
    print(utc(), "V8_EVAL_DONE", arm, status, "flacs=", flacs,
          "sym=", res["symbolic"][arm], "aud=", res["audio"][arm],
          "t4=", res["T4"][arm], "cov=", grp["ALL"], flush=True)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("n1", "bo4", "r9a_v8"), required=True)
    p.add_argument("--out-root", type=Path, default=RUNS)
    p.add_argument("--r9a-ckpt", type=Path, default=R9_A_CKPT)
    return p.parse_args(argv)


if __name__ == "__main__":
    run(parse_args())
