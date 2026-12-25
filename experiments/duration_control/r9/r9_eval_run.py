"""Evaluate R9 placement-ablation checkpoints: T1 + N1 Guard-v7 + real T4 FLAC + BPM/meter."""
import argparse
import re
from pathlib import Path
from statistics import fmean

from r9_common import (
    CLEAN_V9,
    PROMPTS,
    Progress,
    bar_density,
    bpm_matches,
    has_consec_interlude,
    has_midsong_intro,
    meter_matches,
    missing_sung_sections,
    read,
    save,
    save_text,
    utc,
)
from r6_eval_run import REDIRECTS, coverage_report, discover_epochs, training_info
from r7_eval_v6 import t4_render_audio
from r8_decode import symbolic_batch_v8
import r5_eval_run as ev


def epoch_rank_v9(t3_m, t1_m):
    """Rank epochs by Guard-v7 validity, <=5s, zero defects, meter/BPM fidelity & healthy hooks."""
    mrep = t3_m.get("motif_repetition")
    # Do NOT penalize healthy pop hooks (mrep <= 0.52).
    mrep_pen = max(0.0, (mrep if mrep is not None else 1.0) - 0.52) * 1.5
    quality = (
        -mrep_pen
        + 0.45 * (t3_m.get("meter_match_rate") or 0.0)
        + 0.30 * (t3_m.get("bpm_match_rate") or 0.0)
        + 0.25 * (t3_m.get("vocal_sung_pct") or 0.0)
        + 0.20 * (t3_m.get("natural_stop_rate") or 0.0)
        + 0.15 * (t3_m.get("natural_outro_rate") or 0.0)
        + 0.20 * (t1_m.get("within_10pct_all") or 0.0)
        - 0.002 * (t1_m.get("MAE_s") if t1_m.get("MAE_s") is not None else 120.0)
    )
    return (
        int(t3_m["n_valid"] >= 23),
        int(t3_m["within_5s_all"] >= 0.95),
        int(t3_m.get("midsong_intro_count", 1) == 0 and t3_m.get("missing_section_count", 1) == 0),
        round(t3_m["within_5s_all"], 3),
        quality,
    )


def sample_plans_v9(model, prompts, mode, arm_name, out_path, progress):
    result = []
    pos = 0
    while pos < len(prompts):
        batch = prompts[pos:pos + 12]
        rows_out = symbolic_batch_v8(
            model, batch, mode, progress,
            use_section_guard=True, fuse_projections=True, track_nll=False,
        )
        for p, r in zip(batch, rows_out):
            info = ev.fields(dict(p, group=ev.cohort(p["id"])))
            metrics = ev.audit(p, r)
            valid = bool(r.get("abc_valid"))
            abc = r.get("stripped_abc") or ""
            vq = ev.vocal_quality(abc) if valid else {}
            bars, sung, density = bar_density(abc) if valid else (0, 0, 0.0)
            row = {
                **info,
                **r,
                **metrics,
                "max_consec_sung_rest": vq.get("max_consec_sung_rest"),
                "vocal_total_bars": bars,
                "vocal_sung_bars": sung,
                "vocal_sung_pct": density,
                "has_midsong_intro": has_midsong_intro(abc) if valid else False,
                "has_consec_interlude": has_consec_interlude(abc) if valid else False,
                "missing_sung_sections": missing_sung_sections(p.get("lyrics") or "", abc) if valid else True,
                "meter_match": meter_matches(p.get("style"), abc) if valid else False,
                "bpm_match": bpm_matches(p.get("style"), abc) if valid else False,
                "arm": arm_name,
            }
            result.append(row)
        pos += len(rows_out)
        progress.update(progress.n + len(rows_out))
    save(out_path, result)
    return result


def enrich_t3(generated):
    for r in generated:
        if r["abc_valid"] and re.search(r"% \[(?:left=|budget:)", r["stripped_abc"]):
            r["abc_valid"] = False
            r["error"] = "unstripped ABC clock"
    metrics = ev.symbolic_metrics(generated)
    good = [r for r in generated if r["abc_valid"]]
    metrics["vocal_sung_pct"] = fmean(r["vocal_sung_pct"] for r in good) if good else None
    metrics["midsong_intro_count"] = sum(bool(r.get("has_midsong_intro")) for r in good)
    metrics["consec_interlude_count"] = sum(bool(r.get("has_consec_interlude")) for r in good)
    metrics["missing_section_count"] = sum(bool(r.get("missing_sung_sections")) for r in good)
    metrics["meter_match_rate"] = fmean(bool(r.get("meter_match")) for r in good) if good else 0.0
    metrics["bpm_match_rate"] = fmean(bool(r.get("bpm_match")) for r in good) if good else 0.0
    metrics.update({k: sum(r.get(k, 0) for r in generated) for k in REDIRECTS})
    return metrics


def symbolic_eval(args, panel):
    out = args.run_dir
    epochs = discover_epochs(out)
    t1 = args.arm_name + "-T1"
    t3 = args.arm_name + "-N1-T4"
    main = [p for p in panel if not p["is_pair"]]
    pairs = [p for p in panel if p["is_pair"]]
    if (len(main), len(pairs), len({p["id"] for p in panel})) != (24, 12, 36):
        raise ValueError("expected frozen 24 main + 12 matched pair prompts")
    progress = Progress("eval", len(epochs) * 2 * len(main) + len(pairs), path=out / "progress.json")
    sweep, sampled_t1, sampled_t3 = {}, {}, {}
    for epoch in epochs:
        progress.update(operation="load " + epoch)
        model = ev.model_for(out, epoch)
        sampled_t1[epoch] = sample_plans_v9(model, main, "prompt_only", t1, out / f"sweep_t1_{epoch}.json", progress)
        t1_m = ev.symbolic_metrics(sampled_t1[epoch])
        sampled_t3[epoch] = sample_plans_v9(model, main, "prompt_guard_v7", t3, out / f"sweep_t3_{epoch}.json", progress)
        t3_m = enrich_t3(sampled_t3[epoch])
        save(out / f"sweep_t3_{epoch}.json", sampled_t3[epoch])
        sweep[epoch] = {"t1": t1_m, "t3": t3_m}
        save(out / "sweep.json", sweep)
        if epoch != epochs[-1]:
            del model
    best = max(epochs, key=lambda e: epoch_rank_v9(sweep[e]["t3"], sweep[e]["t1"]))
    progress.update(operation="load best", best_epoch=best)
    if best != epochs[-1]:
        del model
        model = ev.model_for(out, best)
    extra = sample_plans_v9(model, pairs, "prompt_only", t1, out / f"{t1}_pairs.json", progress)
    del model
    ev.release_cuda()
    by_id = {r["id"]: r for r in sampled_t1[best] + extra}
    clock = [by_id[p["id"]] for p in panel]
    save(out / f"{t1}.json", clock)
    matched = ev.response(clock)
    generated = sampled_t3[best]
    save(out / f"{t3}.json", generated)
    progress.update(operation="symbolic complete")
    tables = dict(
        best_epoch=best,
        sweep=sweep,
        arm=t3,
        mode="prompt_guard_v7",
        unclocked=True,
        symbolic={t1: dict(sweep[best]["t1"], pair_slope=matched["mean_slope"]), t3: sweep[best]["t3"]},
        pairs={t1: matched},
        t1_slope=matched["mean_slope"],
        **training_info(out, best),
    )
    return tables, generated


def markdown(result):
    def fmt(x):
        return "—" if x is None else f"{x:.5g}"

    best, arm = result["best_epoch"], result["arm"]
    lines = [
        f"# {arm}", "",
        f"Selected **{best}** (`{result['trainable_params']:,}` trainable params, unclocked `prompt_guard_v7`, N=1 + real T4). "
        f"`val_kl_music={fmt(result['val_kl_music'])}`, `t1_slope={fmt(result['t1_slope'])}`.", "",
        "| Epoch | T1 ≤10% | T3 ≤5s | sMAE | Meter% | BPM% | mrep | NatOutro | NatStop |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for epoch, pair in result["sweep"].items():
        t1, t3 = pair["t1"], pair["t3"]
        lines.append(
            f"| {epoch} | {fmt(t1['within_10pct_all'])} | {fmt(t3['within_5s_all'])} | {fmt(t3['MAE_s'])} | "
            f"{fmt(t3.get('meter_match_rate'))} | {fmt(t3.get('bpm_match_rate'))} | "
            f"{fmt(t3['motif_repetition'])} | {fmt(t3['natural_outro_rate'])} | {fmt(t3['natural_stop_rate'])} |"
        )
    lines += ["", "| Eval | Valid / Total | ≤5s | ≤10% | MAE (s) | MAPE (%) |", "|---|---:|---:|---:|---:|---:|"]
    for kind in ("symbolic", "audio", "T4"):
        s = result[kind][arm]
        lines.append(
            f"| {kind} | {s['n_valid']}/{s['n']} | {fmt(s['within_5s_all'])} | "
            f"{fmt(s['within_10pct_all'])} | {fmt(s['MAE_s'])} | {fmt(s['MAPE_pct'])} |"
        )
    return "\n".join(lines) + "\n"


def run(args):
    import torch

    if torch.cuda.device_count() != 1:
        raise RuntimeError("evaluation requires one visible GPU")
    out, panel = args.run_dir, read(PROMPTS)
    tables, generated = symbolic_eval(args, panel)
    arm = tables["arm"]
    renders = t4_render_audio(out, panel, generated)
    ev.release_cuda()
    raw, clean = ev.transcribe(out, panel, renders)
    if not raw:
        save(out / "lyric_partial.json", dict(raw=raw, clean=clean))
    save(out / "lyric_clean_flat.json", clean)
    coverage, groups = coverage_report(panel, generated, raw, clean)
    flacs = sum(r["rendered"] for r in renders)
    screened = sum(r.get("screened", False) for r in renders)
    status = "ok" if flacs == 12 else "partial"
    result = dict(
        tables,
        status=status,
        utc=utc(),
        arm_name=args.arm_name,
        data_dir=str(args.data_dir),
        audio={arm: ev.summary(renders, "audio")},
        T4={arm: ev.summary(renders, "t4")},
        flacs=flacs,
        screened=screened,
        model=ev.MODEL,
        decoder=ev.DECODER,
        lyric_raw=ev.lyric_means(raw),
        lyric_clean=ev.lyric_means(clean),
        coverage=coverage,
        coverage_summary=groups,
    )
    save_text(out / "eval_summary.md", markdown(result))
    save(out / "summary.json", result)
    print(utc(), status, args.arm_name, result["best_epoch"], flacs, "FLACs",
          "sym=", result["symbolic"][arm], "aud=", result["audio"][arm], "t4=", result["T4"][arm], flush=True)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--arm-name", required=True)
    parser.add_argument("--data-dir", type=Path, default=CLEAN_V9)
    args = parser.parse_args(argv)
    if Path(args.arm_name).name != args.arm_name or args.arm_name in ("", ".", ".."):
        parser.error("expected a single arm name")
    return args


if __name__ == "__main__":
    run(parse_args())
