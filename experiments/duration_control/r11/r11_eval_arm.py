"""Unified R11 evaluator: Track-1 Guard-v9 (Base/R9-A/R10-C) & Track-2 R11 (T1 + Guard-v9 + Bo2 + T4)."""
from __future__ import annotations

import argparse
from pathlib import Path
from statistics import fmean, median

import r11_common  # noqa: F401
from r11_audio import t4_render_audio_v11
from r11_common import (
    CLEAN_V11,
    PROMPTS,
    R9_A_CKPT,
    R10_C_CKPT,
    RUNS,
    Progress,
    abc_meter,
    aesthetic_bo_score_v11,
    bar_density,
    bpm_1x_err_pct,
    bpm_1x_matches,
    bpm_matches,
    has_consec_interlude,
    has_midsong_intro,
    interlude_count,
    is_lyric_feasible,
    last_bar_has_vocal,
    max_consec_repeat_blocks,
    meter_matches,
    missing_sung_sections,
    note_syl_ratio,
    outro_stats,
    parse_prompt_meter,
    product_metrics,
    read,
    save,
    sec_after_outro,
    utc,
    with_independent_seeds,
)
from r11_decode import symbolic_batch_v11
from r6_eval_run import REDIRECTS, coverage_report, discover_epochs, training_info
import r5_eval_run as ev


def enrich_row_v11(p, r, arm, k=0):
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
    os_info = outro_stats(abc) if valid else {"has_outro": False, "outro_bars": 0, "outro_vocal_bars": 0, "sec_after_outro": False}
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
        "sec_after_outro": os_info["sec_after_outro"],
        "outro_bars": os_info["outro_bars"],
        "outro_vocal_bars": os_info["outro_vocal_bars"],
        "last_bar_has_vocal": last_bar_has_vocal(abc) if valid else False,
        "interlude_count": interlude_count(abc) if valid else 0,
        "max_consec_repeat_blocks": max_consec_repeat_blocks(abc) if valid else 0,
        "draw_k": k,
        "arm": arm,
    }
    row["aesthetic_bo_score_v11"] = aesthetic_bo_score_v11(p, row)
    return row


def symbolic_summary_v11(generated):
    m = ev.symbolic_metrics(generated)
    good = [r for r in generated if r["abc_valid"]]
    bpm_errs = [r["bpm_1x_err_pct"] for r in good if r.get("bpm_1x_err_pct") is not None]
    m.update(
        vocal_sung_pct=fmean(r["vocal_sung_pct"] for r in good) if good else None,
        midsong_intro_count=sum(bool(r.get("has_midsong_intro")) for r in good),
        consec_interlude_count=sum(bool(r.get("has_consec_interlude")) for r in good),
        missing_section_count=sum(bool(r.get("missing_sung_sections")) for r in good),
        sec_after_outro_count=sum(bool(r.get("sec_after_outro")) for r in good),
        last_bar_has_vocal_count=sum(bool(r.get("last_bar_has_vocal")) for r in good),
        interludes_ge3_count=sum(int(r.get("interlude_count") or 0) >= 3 for r in good),
        repeat_blocks_ge2_count=sum(int(r.get("max_consec_repeat_blocks") or 0) >= 2 for r in good),
        sampled_end_count=sum(r.get("end_reason") == "sampled_abc_end" for r in good),
        aligned_end_count=sum(r.get("end_reason") == "aligned_abc_end" for r in good),
        no_outro_count=sum(not r.get("seen_outro") for r in good),
        meter_match_rate=fmean(bool(r.get("meter_match")) for r in good) if good else 0.0,
        bad_24_count=sum(bool(r.get("bad_24")) for r in good),
        bpm_1x_match_rate=fmean(bool(r.get("bpm_1x_match")) for r in good) if good else 0.0,
        bpm_match_rate=fmean(bool(r.get("bpm_match")) for r in good) if good else 0.0,
        median_bpm_1x_err_pct=median(bpm_errs) if bpm_errs else None,
        mean_note_syl_ratio=fmean(r["note_syl_ratio"] for r in good) if good else None,
        key_change_error_count=sum(bool(r.get("key_change_error")) for r in generated),
        independent_seeds=True,
    )
    m.update({k: sum(r.get(k, 0) for r in generated) for k in REDIRECTS})
    return m


def needs_bo2_retry(row: dict) -> bool:
    if not row.get("abc_valid") or row.get("truncated"):
        return True
    if row.get("end_reason") != "sampled_abc_end":
        return True
    if row.get("sec_after_outro") or row.get("last_bar_has_vocal"):
        return True
    if float(row.get("motif_repetition") or 0.0) > 0.52:
        return True
    if int(row.get("interlude_count") or 0) >= 3 or int(row.get("max_consec_repeat_blocks") or 0) >= 2:
        return True
    if int(row.get("max_consec_sung_rest") or 0) > 4:
        return True
    if row.get("note_syl_ratio") is not None and float(row["note_syl_ratio"]) < 0.80:
        return True
    return False


def sample_with_mode(model, prompts, mode, arm, progress=None, track_nll=False):
    out = []
    pos = 0
    while pos < len(prompts):
        chunk = prompts[pos:pos + 12]
        rows_out = symbolic_batch_v11(
            model, chunk, mode, progress,
            use_section_guard=True, fuse_projections=True, track_nll=track_nll,
        )
        for p, r in zip(chunk, rows_out):
            out.append(enrich_row_v11(p, r, arm, 0))
        pos += len(rows_out)
        if progress:
            progress.update(progress.n + len(rows_out))
    return out


def render_and_score(out_dir, panel, selected, arm, extra_meta):
    renders = t4_render_audio_v11(out_dir, panel, selected)
    ev.release_cuda()
    raw, clean = ev.transcribe(out_dir, panel, renders)
    save(out_dir / "lyric_clean_flat.json", clean)
    cov, grp = coverage_report(panel, selected, raw, clean)
    flacs = sum(r["rendered"] for r in renders)
    prod = product_metrics(selected, renders, cov)
    sym_m = symbolic_summary_v11(selected)
    res = dict(
        status="ok" if flacs == 12 else "partial",
        utc=utc(),
        arm=arm,
        flacs=flacs,
        symbolic={arm: sym_m},
        audio={arm: ev.summary(renders, "audio")},
        T4={arm: ev.summary(renders, "t4")},
        product=prod,
        lyric_clean=ev.lyric_means(clean),
        coverage=cov,
        coverage_summary=grp,
        **extra_meta,
    )
    save(out_dir / "summary.json", res)
    print(
        utc(), "R11_EVAL_DONE", arm, res["status"], "flacs=", flacs,
        "sampled_end=", sym_m["sampled_end_count"],
        "sao=", sym_m["sec_after_outro_count"],
        "lb_voc=", sym_m["last_bar_has_vocal_count"],
        "eff=", f"{prod['effective_pass_rate']:.2%}",
        "nat=", f"{prod['natural_end_rate']:.2%}",
        "lyr=", f"{prod['lyric_complete_rate']:.2%}",
        "rep=", f"{prod['no_excess_repeat_rate']:.2%}",
        "aud=", res["audio"][arm],
        flush=True,
    )
    return res


def run_track1(mode_key, out_root, r9a_ckpt, r10c_ckpt):
    from peft import PeftModel

    panel = with_independent_seeds(read(PROMPTS))
    main_prompts = [p for p in panel if not p["is_pair"]]
    assert len(main_prompts) == 24

    if mode_key == "base_v9_n1":
        arm, dec_mode, n_draws, ckpt, do_bo2 = "Base-Guard-v9-N1-T4", "base_guard_v9", 1, None, False
    elif mode_key == "base_v9_bo4":
        arm, dec_mode, n_draws, ckpt, do_bo2 = "Base-Guard-v9-Bo4-T4", "base_guard_v9", 4, None, False
    elif mode_key == "r9a_v9":
        arm, dec_mode, n_draws, ckpt, do_bo2 = "R9-A-v9-CBo2-T4", "prompt_guard_v9", 1, r9a_ckpt, True
    else:
        arm, dec_mode, n_draws, ckpt, do_bo2 = "R10-C-v9-CBo2-T4", "prompt_guard_v9", 1, r10c_ckpt, True

    out = out_root / arm
    out.mkdir(parents=True, exist_ok=True)
    if ckpt is None:
        model = ev.dp.base_model().requires_grad_(False)
    else:
        model = ev.dp.merge(PeftModel.from_pretrained(ev.dp.base_model(), str(ckpt), local_files_only=True).eval())

    progress = Progress("stage1", len(main_prompts) * n_draws, "draws", path=out / "progress.json")
    draws_by_id = {p["id"]: [] for p in main_prompts}
    jobs = [(p, k, dict(p, seed=p["seed"] + 1000 * k)) for p in main_prompts for k in range(n_draws)]
    pos = 0
    while pos < len(jobs):
        chunk = jobs[pos:pos + 12]
        outs = symbolic_batch_v11(model, [x[2] for x in chunk], dec_mode, progress, True, True, track_nll=(n_draws > 1 or do_bo2))
        for (p, k, _), r in zip(chunk, outs):
            draws_by_id[p["id"]].append(enrich_row_v11(p, r, arm, k))
        pos += len(outs)
        progress.update(pos)

    bo2_retries = 0
    if do_bo2:
        retry_ps = [p for p in main_prompts if needs_bo2_retry(draws_by_id[p["id"]][0])]
        bo2_retries = len(retry_ps)
        if retry_ps:
            rjobs = [dict(p, seed=p["seed"] + 1000) for p in retry_ps]
            pos = 0
            while pos < len(rjobs):
                chunk = rjobs[pos:pos + 12]
                orig = retry_ps[pos:pos + len(chunk)]
                outs = symbolic_batch_v11(model, chunk, dec_mode, progress, True, True, track_nll=True)
                for p, r in zip(orig, outs):
                    draws_by_id[p["id"]].append(enrich_row_v11(p, r, arm, 1))
                pos += len(outs)
    del model
    ev.release_cuda()
    save(out / "all_draws.json", draws_by_id)
    selected = [min(draws_by_id[p["id"]], key=lambda r: r["aesthetic_bo_score_v11"]) for p in main_prompts]
    save(out / f"{arm}.json", selected)
    render_and_score(out, panel, selected, arm, {"guard": "v9", "track": 1, "bo2_retries": bo2_retries, "mean_draws": (24 + bo2_retries) / 24.0 if do_bo2 else float(n_draws)})


def epoch_rank_v11(t1_m, t3_m, t1_slope):
    """Prioritize direct duration learning (T1 MAE & slope) + natural-end & structure."""
    t1_mae = t1_m.get("MAE_s") if t1_m.get("MAE_s") is not None else 120.0
    slope_bonus = max(-0.5, min(1.0, float(t1_slope or 0.0))) * 0.6
    score = (
        0.5 * (t3_m.get("sampled_end_count", 0) / 24.0)
        - 0.3 * (t3_m.get("sec_after_outro_count", 0) / 24.0)
        - 0.2 * (t3_m.get("last_bar_has_vocal_count", 0) / 24.0)
        - 0.2 * max(0.0, (t3_m.get("motif_repetition") or 0.0) - 0.48)
        + 0.4 * (t1_m.get("within_10pct_all") or 0.0)
        - 0.008 * t1_mae
        + slope_bonus
    )
    return (
        int(t3_m["n_valid"] >= 23),
        int(t3_m["within_5s_all"] >= 0.90),
        score,
    )


def run_r11_arm(args):
    out = args.run_dir
    panel = with_independent_seeds(read(PROMPTS))
    main = [p for p in panel if not p["is_pair"]]
    pairs = [p for p in panel if p["is_pair"]]
    epochs = discover_epochs(out)
    t1_mode = "r11_clock_only" if args.clocked else "prompt_only"
    t3_mode = "r11_guard_v9" if args.clocked else "prompt_guard_v9"
    t1_arm = args.arm_name + "-T1"
    t3_arm = args.arm_name + "-CBo2-T4"

    progress = Progress("eval", len(epochs) * 2 * len(main) + len(pairs), path=out / "progress.json")
    sweep, sampled_t1, sampled_t3 = {}, {}, {}
    for epoch in epochs:
        progress.update(operation="load " + epoch)
        model = ev.model_for(out, epoch)
        r_t1 = sample_with_mode(model, main, t1_mode, t1_arm, progress, track_nll=False)
        r_t1_pairs = sample_with_mode(model, pairs, t1_mode, t1_arm, progress, track_nll=False)
        t1_slope = ev.response(r_t1 + r_t1_pairs)["mean_slope"]
        t1_m = dict(symbolic_summary_v11(r_t1), pair_slope=t1_slope)
        r_t3 = sample_with_mode(model, main, t3_mode, t3_arm, progress, track_nll=True)
        t3_m = symbolic_summary_v11(r_t3)
        sampled_t1[epoch] = r_t1 + r_t1_pairs
        sampled_t3[epoch] = r_t3
        sweep[epoch] = {"t1": t1_m, "t3": t3_m, "t1_slope": t1_slope}
        save(out / "sweep.json", sweep)
        if epoch != epochs[-1]:
            del model

    best = max(epochs, key=lambda e: epoch_rank_v11(sweep[e]["t1"], sweep[e]["t3"], sweep[e]["t1_slope"]))
    if best != epochs[-1]:
        del model
        model = ev.model_for(out, best)

    # Save pure unguarded T1 results for best epoch (measures direct duration control!).
    save(out / f"{t1_arm}.json", sampled_t1[best])

    # Conditional Bo2 retry on Guard-v9 stage-1 draws.
    draws_by_id = {r["id"]: [r] for r in sampled_t3[best]}
    retry_ps = [p for p in main if needs_bo2_retry(draws_by_id[p["id"]][0])]
    if retry_ps:
        rjobs = [dict(p, seed=p["seed"] + 1000) for p in retry_ps]
        pos = 0
        while pos < len(rjobs):
            chunk = rjobs[pos:pos + 12]
            orig = retry_ps[pos:pos + len(chunk)]
            outs = symbolic_batch_v11(model, chunk, t3_mode, progress, True, True, track_nll=True)
            for p, r in zip(orig, outs):
                draws_by_id[p["id"]].append(enrich_row_v11(p, r, t3_arm, 1))
            pos += len(outs)
    del model
    ev.release_cuda()
    save(out / "all_draws.json", draws_by_id)
    selected = [min(draws_by_id[p["id"]], key=lambda r: r["aesthetic_bo_score_v11"]) for p in main]
    save(out / f"{t3_arm}.json", selected)

    meta = dict(
        best_epoch=best,
        sweep=sweep,
        clocked=bool(args.clocked),
        guard="v9",
        track=2,
        t1_mode=t1_mode,
        t3_mode=t3_mode,
        t1_MAE_s=sweep[best]["t1"]["MAE_s"],
        t1_w5=sweep[best]["t1"]["within_5s_all"],
        t1_slope=sweep[best]["t1_slope"],
        bo2_retries=len(retry_ps),
        mean_draws=(24 + len(retry_ps)) / 24.0,
        **training_info(out, best),
    )
    render_and_score(out, panel, selected, t3_arm, meta)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    t1 = sub.add_parser("track1")
    t1.add_argument("--mode", choices=("base_v9_n1", "base_v9_bo4", "r9a_v9", "r10c_v9"), required=True)
    t1.add_argument("--out-root", type=Path, default=RUNS)
    t1.add_argument("--r9a-ckpt", type=Path, default=R9_A_CKPT)
    t1.add_argument("--r10c-ckpt", type=Path, default=R10_C_CKPT)
    t2 = sub.add_parser("arm")
    t2.add_argument("--arm-name", required=True)
    t2.add_argument("--run-dir", type=Path, required=True)
    t2.add_argument("--data-dir", type=Path, default=CLEAN_V11)
    t2.add_argument("--clocked", action="store_true")
    args = p.parse_args()
    if args.cmd == "track1":
        run_track1(args.mode, args.out_root, args.r9a_ckpt, args.r10c_ckpt)
    else:
        run_r11_arm(args)


if __name__ == "__main__":
    main()
