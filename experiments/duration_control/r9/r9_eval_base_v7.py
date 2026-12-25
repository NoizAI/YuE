"""Zero-training evaluation of frozen Base + Guard-v7 + real Stage-2 T4 (N1 or aesthetic Bo4)."""
import argparse
import time
from pathlib import Path
from statistics import fmean

from r9_common import (
    PROMPTS,
    RUNS,
    Progress,
    aesthetic_bo_score_v9,
    bar_density,
    bpm_matches,
    has_consec_interlude,
    has_midsong_intro,
    is_natural_end,
    meter_matches,
    missing_sung_sections,
    read,
    save,
    utc,
)
from r6_eval_run import REDIRECTS, coverage_report
from r7_eval_v6 import t4_render_audio
from r8_decode import symbolic_batch_v8
import r5_eval_run as ev


def enrich_row(p, r, arm, k):
    info = ev.fields(dict(p, group=ev.cohort(p["id"])))
    metrics = ev.audit(p, r)
    valid = bool(r.get("abc_valid"))
    abc = r.get("stripped_abc") or ""
    vq = ev.vocal_quality(abc) if valid else {}
    bars, sung, pct = bar_density(abc) if valid else (0, 0, 0.0)
    row = {
        **info,
        **r,
        **metrics,
        "max_consec_sung_rest": vq.get("max_consec_sung_rest"),
        "vocal_total_bars": bars,
        "vocal_sung_bars": sung,
        "vocal_sung_pct": pct,
        "has_midsong_intro": has_midsong_intro(abc) if valid else False,
        "has_consec_interlude": has_consec_interlude(abc) if valid else False,
        "missing_sung_sections": missing_sung_sections(p.get("lyrics") or "", abc) if valid else True,
        "meter_match": meter_matches(p.get("style"), abc) if valid else False,
        "bpm_match": bpm_matches(p.get("style"), abc) if valid else False,
        "natural_end": is_natural_end(r),
        "draw_k": k,
        "arm": arm,
    }
    row["aesthetic_bo_score_v9"] = aesthetic_bo_score_v9(p, row)
    return row


def symbolic_summary(generated):
    m = ev.symbolic_metrics(generated)
    good = [r for r in generated if r["abc_valid"]]
    m["vocal_sung_pct"] = fmean(r["vocal_sung_pct"] for r in good) if good else None
    m["midsong_intro_count"] = sum(bool(r.get("has_midsong_intro")) for r in good)
    m["consec_interlude_count"] = sum(bool(r.get("has_consec_interlude")) for r in good)
    m["missing_section_count"] = sum(bool(r.get("missing_sung_sections")) for r in good)
    m["meter_match_rate"] = fmean(bool(r.get("meter_match")) for r in good) if good else 0.0
    m["bpm_match_rate"] = fmean(bool(r.get("bpm_match")) for r in good) if good else 0.0
    m.update({k: sum(r.get(k, 0) for r in generated) for k in REDIRECTS})
    return m


def run(args):
    import torch

    if torch.cuda.device_count() != 1:
        raise RuntimeError("requires one visible GPU")
    panel = read(PROMPTS)
    main_prompts = [p for p in panel if not p["is_pair"]]
    assert len(main_prompts) == 24
    n_draws = 1 if args.mode == "n1" else 4
    arm = "Base-Guard-v7-N1-T4" if args.mode == "n1" else "Base-Guard-v7-Bo4-T4"
    out = args.out_root / arm
    out.mkdir(parents=True, exist_ok=True)

    t0 = time.monotonic()
    model = ev.dp.base_model().requires_grad_(False)
    jobs = [(p, k, dict(p, seed=p["seed"] + 1000 * k)) for p in main_prompts for k in range(n_draws)]
    progress = Progress("stage1", len(jobs), "draws", path=out / "progress.json")
    draws_by_id = {p["id"]: [] for p in main_prompts}
    cursor = 0
    while cursor < len(jobs):
        chunk = jobs[cursor:cursor + 12]
        rows_out = symbolic_batch_v8(
            model,
            [jp for _, _, jp in chunk],
            "base_guard_v7",
            progress,
            use_section_guard=True,
            fuse_projections=True,
            track_nll=True,
        )
        for (p, k, _), rr in zip(chunk, rows_out):
            draws_by_id[p["id"]].append(enrich_row(p, rr, arm, k))
        cursor += len(rows_out)
        progress.update(cursor)
    stage1_s = round(time.monotonic() - t0, 1)
    del model
    ev.release_cuda()

    if n_draws > 1:
        save(out / "all_bo4_draws.json", draws_by_id)
    selected = [min(draws_by_id[p["id"]], key=lambda r: r["aesthetic_bo_score_v9"]) for p in main_prompts]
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
        zero_training=True,
        stage1_s=stage1_s,
        symbolic={arm: symbolic_summary(selected)},
        audio={arm: ev.summary(renders, "audio")},
        T4={arm: ev.summary(renders, "t4")},
        flacs=flacs,
        lyric_clean=ev.lyric_means(clean),
        coverage=cov,
        coverage_summary=grp,
    )
    save(out / "summary.json", res)
    print(utc(), "BASE_V7_DONE", arm, status, "flacs=", flacs,
          "sym=", res["symbolic"][arm], "aud=", res["audio"][arm],
          "t4=", res["T4"][arm], "cov=", grp["ALL"], flush=True)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("n1", "bo4"), required=True)
    p.add_argument("--out-root", type=Path, default=RUNS)
    return p.parse_args(argv)


if __name__ == "__main__":
    run(parse_args())
