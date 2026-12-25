"""Evaluate R7 unclocked checkpoints on BOTH T1 (prompt_only) and T3 (prompt_guard_v5)."""
import argparse
import re
from pathlib import Path
from statistics import fmean

from r7_common import CLEAN_V7, PROMPTS, Progress, bar_density, lyric_coverage, read, rows, save, save_text, utc
from r6_eval_run import REDIRECTS, coverage_report, discover_epochs, plans, training_info
import r5_eval_run as ev


def epoch_rank(t3_m, t1_m):
    """Rank epochs by production T3 validity/timing, low mrep, high sung, low rest, and T1 responsiveness."""
    quality = (
        -(t3_m.get("motif_repetition") if t3_m.get("motif_repetition") is not None else 1.0)
        + 0.35 * (t3_m.get("vocal_sung_pct") or 0.0)
        - 0.03 * (t3_m.get("max_consec_sung_rest") if t3_m.get("max_consec_sung_rest") is not None else 10)
        + 0.25 * (t1_m.get("within_10pct_all") or 0.0)
        - 0.002 * (t1_m.get("MAE_s") if t1_m.get("MAE_s") is not None else 120.0)
    )
    return (
        int(t3_m["n_valid"] >= 23),
        int(t3_m["within_5s_all"] >= 0.95),
        round(t3_m["within_5s_all"], 3),
        quality,
    )


def enrich_t3(generated):
    for r in generated:
        if r["abc_valid"] and re.search(r"% \[(?:left=|budget:)", r["stripped_abc"]):
            r["abc_valid"] = False
            r["error"] = "unstripped ABC clock"
        bars, sung, density = bar_density(r["stripped_abc"]) if r["abc_valid"] else (0, 0, 0.)
        r.update(vocal_total_bars=bars, vocal_sung_bars=sung, vocal_sung_pct=density)
    metrics = ev.symbolic_metrics(generated)
    good = [r for r in generated if r["abc_valid"]]
    metrics["vocal_sung_pct"] = fmean(r["vocal_sung_pct"] for r in good) if good else None
    metrics.update({k: sum(r[k] for r in generated) for k in REDIRECTS})
    return metrics


def symbolic_eval(args, panel):
    out = args.run_dir
    epochs = discover_epochs(out)
    t1, t3 = args.arm_name + "-T1", args.arm_name + "-T3-v2"
    main = [p for p in panel if not p["is_pair"]]
    pairs = [p for p in panel if p["is_pair"]]
    if (len(main), len(pairs), len({p["id"] for p in panel})) != (24, 12, 36):
        raise ValueError("expected frozen 24 main + 12 matched pair prompts")
    progress = Progress("eval", len(epochs) * 2 * len(main) + len(pairs), path=out / "progress.json")
    sweep, sampled_t1, sampled_t3 = {}, {}, {}
    for epoch in epochs:
        progress.update(operation="load " + epoch)
        model = ev.model_for(out, epoch)
        sampled_t1[epoch] = plans(model, main, "prompt_only", t1, out / f"sweep_t1_{epoch}.json", progress)
        t1_m = ev.symbolic_metrics(sampled_t1[epoch])
        sampled_t3[epoch] = plans(model, main, "prompt_guard_v5", t3, out / f"sweep_t3_{epoch}.json", progress)
        t3_m = enrich_t3(sampled_t3[epoch])
        save(out / f"sweep_t3_{epoch}.json", sampled_t3[epoch])
        sweep[epoch] = {"t1": t1_m, "t3": t3_m}
        save(out / "sweep.json", sweep)
        if epoch != epochs[-1]:
            del model
    best = max(epochs, key=lambda e: epoch_rank(sweep[e]["t3"], sweep[e]["t1"]))
    progress.update(operation="load best", best_epoch=best)
    if best != epochs[-1]:
        del model
        model = ev.model_for(out, best)
    extra = plans(model, pairs, "prompt_only", t1, out / f"{t1}_pairs.json", progress)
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
        best_epoch=best, sweep=sweep, arm=t3, mode="prompt_guard_v5", unclocked=True,
        symbolic={t1: dict(sweep[best]["t1"], pair_slope=matched["mean_slope"]), t3: sweep[best]["t3"]},
        pairs={t1: matched}, t1_slope=matched["mean_slope"], **training_info(out, best),
    )
    return tables, generated


def markdown(result):
    def fmt(x):
        return "—" if x is None else f"{x:.5g}"

    best, arm = result["best_epoch"], result["arm"]
    lines = [
        f"# {arm}", "",
        f"Selected **{best}** (`{result['trainable_params']:,}` trainable params, unclocked `prompt_guard_v5`). "
        f"`val_kl_music={fmt(result['val_kl_music'])}`, `t1_slope={fmt(result['t1_slope'])}`.", "",
        "| Epoch | T1 valid | T1 ≤10% | T1 MAE | T3 valid | T3 ≤5s | T3 MAE | T3 mrep | T3 sung | T3 max_rest |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for epoch, pair in result["sweep"].items():
        t1, t3 = pair["t1"], pair["t3"]
        lines.append(
            f"| {epoch} | {t1['n_valid']}/24 | {fmt(t1['within_10pct_all'])} | {fmt(t1['MAE_s'])} | "
            f"{t3['n_valid']}/24 | {fmt(t3['within_5s_all'])} | {fmt(t3['MAE_s'])} | "
            f"{fmt(t3['motif_repetition'])} | {fmt(t3['vocal_sung_pct'])} | {fmt(t3['max_consec_sung_rest'])} |"
        )
    lines += ["", "| Eval | Valid / Total | ≤5s | ≤10% | MAE (s) |", "|---|---:|---:|---:|---:|"]
    for kind in ("symbolic", "audio", "T4"):
        s = result[kind][arm]
        lines.append(f"| {kind} | {s['n_valid']}/{s['n']} | {fmt(s['within_5s_all'])} | {fmt(s['within_10pct_all'])} | {fmt(s['MAE_s'])} |")
    c = result["coverage_summary"]["ALL"]
    lines += ["", f"Whisper ALL (n={c['n']}): recall={fmt(c['lyric_recall'])}, 1st={fmt(c['first_line_hit'])}, "
              f"last={fmt(c['last_line_hit'])}, sung={fmt(c['vocal_sung_pct'])}, max_rest={fmt(c['max_rest_max'])}, "
              f"CER={fmt(c['cer_clean'])}, WER={fmt(c['wer_clean'])}."]
    return "\n".join(lines) + "\n"


def run(args):
    import torch
    if torch.cuda.device_count() != 1:
        raise RuntimeError("evaluation requires one visible GPU")
    out, panel = args.run_dir, read(PROMPTS)
    tables, generated = symbolic_eval(args, panel)
    arm = tables["arm"]
    renders, screens = ev.audio_eval(out, panel, generated)
    ev.release_cuda()
    raw, clean = ev.transcribe(out, panel, renders)
    if not raw:
        save(out / "lyric_partial.json", dict(raw=raw, clean=clean))
    save(out / "lyric_clean_flat.json", clean)
    coverage, groups = coverage_report(panel, generated, raw, clean)
    flacs = sum(r["rendered"] for r in renders)
    screened = sum(r["screened"] for r in screens)
    status = "ok" if flacs == screened == len(raw) == 12 else "partial"
    result = dict(
        tables, status=status, utc=utc(), arm_name=args.arm_name, data_dir=str(args.data_dir),
        audio={arm: ev.summary(renders, "audio")}, T4={arm: ev.summary(screens, "t4")},
        flacs=flacs, screened=screened, model=ev.MODEL, decoder=ev.DECODER,
        lyric_raw=ev.lyric_means(raw), lyric_clean=ev.lyric_means(clean),
        coverage=coverage, coverage_summary=groups,
    )
    save_text(out / "eval_summary.md", markdown(result))
    save(out / "summary.json", result)
    print(utc(), status, args.arm_name, result["best_epoch"], flacs, "FLACs", flush=True)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--arm-name", required=True)
    parser.add_argument("--data-dir", type=Path, default=CLEAN_V7)
    args = parser.parse_args(argv)
    if Path(args.arm_name).name != args.arm_name or args.arm_name in ("", ".", ".."):
        parser.error("expected a single arm name")
    return args


if __name__ == "__main__":
    run(parse_args())
