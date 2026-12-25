"""Select an R6 checkpoint on clock-only prompts and evaluate guarded generation."""
import argparse
import re
from pathlib import Path
from statistics import fmean

from r6_common import DATA, PROMPTS, Progress, bar_density, lyric_coverage, read, rows, save, save_text, utc
from r6_decode import symbolic_batch_with_nll
import r5_eval_run as ev

REDIRECTS = ("intro_redirects", "interlude_redirects", "interlude_exits")


def discover_epochs(out):
    epochs = sorted(
        (p.name for p in (out / "checkpoints").glob("epoch*") if p.is_dir()),
        key=lambda e: int(e.removeprefix("epoch")),
    )
    if not epochs:
        raise ValueError(f"no checkpoints found under {out / 'checkpoints'}")
    return epochs


def plans(model, prompts, mode, arm, path, progress):
    result = []
    while len(result) < len(prompts):
        chunk = prompts[len(result):len(result)+12]
        progress.update(operation=path.stem, batch_size=len(chunk), arm_completed=len(result))
        generated = symbolic_batch_with_nll(
            model, chunk, mode, progress, use_section_guard=True, track_nll=False)
        if not 0 < len(generated) <= len(chunk):
            raise RuntimeError("invalid symbolic batch size")
        for p, row in zip(chunk, generated):
            info = ev.fields(dict(p, group=ev.cohort(p["id"])))
            metrics = ev.audit(p, row)
            metrics["max_consec_sung_rest"] = (ev.vocal_quality(row["stripped_abc"])["max_consec_sung_rest"]
                                               if row["abc_valid"] else None)
            result.append({**info, **row, **metrics, "arm": arm})
        save(path, result)
        progress.update(progress.n+len(generated), arm_completed=len(result),
                        abc_valid=sum(r["abc_valid"] for r in result))
    return result


def epoch_rank(score, probe):
    mae = score["MAE_s"]
    return (score["within_5s_all"], -mae if mae is not None else -float("inf"),
            probe["mean_p_abc_end_given_0q"])


def training_info(out, best):
    training = read(out / "training.json")
    metadata = {**training.get("audit", {}), **training}
    epoch = int(best.removeprefix("epoch"))
    validation = next((r for r in training.get("validation", []) if r["epoch"] == epoch), {})
    if "val_kl_music" not in validation:
        validation = next(r for r in rows(out / "train_trace.jsonl")
                          if r["operation"] == "validation" and r["epoch"] == epoch)
    info = {k: metadata[k] for k in ("trainable_params", "start_layer", "target_scope", "rank",
                                     "alpha", "beta", "weights")}
    info.update({k: metadata[k] for k in ("learning_rate", "replay_ce_weight") if k in metadata})
    info.update({k: v for k, v in validation.items() if k.startswith("val_kl_music")})
    if "val_kl_music" not in info:
        raise ValueError(f"missing Base validation KL for {best}")
    return info


def symbolic_eval(args, panel):
    out = args.run_dir
    unclocked = args.unclocked or read(out / "training.json").get("unclocked", False)
    t1_mode = "prompt_only" if unclocked else "clock_only"
    t3_mode = "prompt_guard_v5" if unclocked else "r5_guard_v2"
    epochs = discover_epochs(out)
    t1, t3 = args.arm_name + "-T1", args.arm_name + "-T3-v2"
    main = [p for p in panel if not p["is_pair"]]
    pairs = [p for p in panel if p["is_pair"]]
    if (len(main), len(pairs), len({p["id"] for p in panel})) != (24, 12, 36):
        raise ValueError("expected the frozen 24 main and 12 matched prompts")
    progress = Progress("eval", len(epochs)*len(main) + len(panel), path=out / "progress.json")
    batches = None
    if not unclocked:
        progress.update(operation="prepare closing probe")
        batches = ev.probe_batches(args.data_dir)
    probes, sweep, sampled = {}, {}, {}
    for epoch in epochs:
        progress.update(operation="load " + epoch)
        model = ev.model_for(out, epoch)
        if unclocked:
            probes[epoch] = {"n": 0, "mean_p_abc_end_given_0q": 0.0}
        else:
            progress.update(operation="closing probe " + epoch)
            probes[epoch] = ev.probe(model, batches)
        save(out / "probe.json", probes)
        sampled[epoch] = plans(model, main, t1_mode, t1, out / f"sweep_{epoch}.json", progress)
        sweep[epoch] = ev.symbolic_metrics(sampled[epoch])
        save(out / "sweep.json", sweep)
        if epoch != epochs[-1]:
            del model
    del batches
    best = max(epochs, key=lambda e: epoch_rank(sweep[e], probes[e]))
    progress.update(operation="load best", best_epoch=best)
    if best != epochs[-1]:
        del model
        model = ev.model_for(out, best)
    # Reuse the selected 24 exact draws. The 12 T1 entries represent six slope pairs.
    extra = plans(model, pairs, t1_mode, t1, out / f"{t1}_pairs.json", progress)
    by_id = {r["id"]: r for r in sampled[best] + extra}
    clock = [by_id[p["id"]] for p in panel]
    save(out / f"{t1}.json", clock)
    matched = ev.response(clock)
    path = out / f"{t3}.json"
    generated = plans(model, main, t3_mode, t3, path, progress)
    del model
    ev.release_cuda()
    for r in generated:
        if r["abc_valid"] and re.search(r"% \[(?:left=|budget:)", r["stripped_abc"]):
            r["abc_valid"] = False
            r["error"] = "unstripped ABC clock"
        bars, sung, density = bar_density(r["stripped_abc"]) if r["abc_valid"] else (0, 0, 0.)
        r.update(vocal_total_bars=bars, vocal_sung_bars=sung, vocal_sung_pct=density)
    save(path, generated)
    metrics = ev.symbolic_metrics(generated)
    good = [r for r in generated if r["abc_valid"]]
    metrics["vocal_sung_pct"] = fmean(r["vocal_sung_pct"] for r in good) if good else None
    metrics.update({k: sum(r[k] for r in generated) for k in REDIRECTS})
    progress.update(operation="symbolic complete")
    tables = dict(best_epoch=best, sweep=sweep, probe=probes, arm=t3, mode=t3_mode, unclocked=unclocked,
                  symbolic={t1: dict(sweep[best], pair_slope=matched["mean_slope"]), t3: metrics},
                  pairs={t1: matched}, t1_slope=matched["mean_slope"], **training_info(out, best))
    return tables, generated


def coverage_report(panel, generated, raw, clean):
    by_id = {r["id"]: r for r in generated}
    items, groups = {}, {}
    for p in panel:
        i = p["id"]
        if i not in raw:
            continue
        r = by_id[i]
        scores = lyric_coverage(p, raw[i]["transcript"], raw[i]["language"])
        items[i] = dict(scores, metric=raw[i]["metric"], rate_raw=raw[i]["rate"],
                        rate_clean=clean[i]["rate"], vocal_sung_pct=r["vocal_sung_pct"],
                        max_consec_sung_rest=r["max_consec_sung_rest"])
    for group in ("ALL", *ev.GROUPS):
        subset = [r for i, r in items.items() if group == "ALL" or ev.cohort(i) == group]
        stats = dict(n=len(subset), max_rest_max=max(
            (r["max_consec_sung_rest"] for r in subset), default=None))
        for k in ("lyric_recall", "first_line_hit", "last_line_hit", "vocal_sung_pct"):
            values = [r[k] for r in subset if r[k] is not None]
            stats[k] = fmean(values) if values else None
        for metric in ("cer", "wer"):
            values = [r["rate_clean"] for r in subset if r["metric"] == metric]
            stats[metric + "_clean"] = fmean(values) if values else None
        groups[group] = stats
    return items, groups


def markdown(result):
    def fmt(x):
        return "—" if x is None else f"{x:.5g}"

    best, arm = result["best_epoch"], result["arm"]
    lines = [f"# {arm}", "",
             f"Selected **{best}** with {result['trainable_params']:,} trainable parameters. "
             f"Music KL on validation was {fmt(result['val_kl_music'])}.", "",
             "| Clock-only epoch | Within 5 s | MAE (s) | P(ABC_END given 0q) |",
             "|---|---:|---:|---:|"]
    for epoch, s in result["sweep"].items():
        p = result["probe"][epoch]["mean_p_abc_end_given_0q"]
        lines.append(f"| {epoch} | {fmt(s['within_5s_all'])} | {fmt(s['MAE_s'])} | {fmt(p)} |")
    lines += ["", f"T1 mean matched-pair slope was {fmt(result['t1_slope'])}.", "",
              "| Evaluation | Valid / total | Within 5 s | MAE (s) |", "|---|---:|---:|---:|"]
    for kind in ("symbolic", "audio", "T4"):
        s = result[kind][arm]
        lines.append(f"| {kind} | {s['n_valid']} / {s['n']} | {fmt(s['within_5s_all'])} | {fmt(s['MAE_s'])} |")
    s = result["symbolic"][arm]
    lines += ["", f"Motif repetition was {fmt(s['motif_repetition'])}. "
              f"The guard recorded {s['intro_redirects']} intro redirects, "
              f"{s['interlude_redirects']} interlude redirects and {s['interlude_exits']} interlude exits.",
              "", "| ASR group | N | Recall | First hit | Last hit | Sung | Longest rest | CER | WER |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for group, s in result["coverage_summary"].items():
        values = [fmt(s[k]) for k in ("lyric_recall", "first_line_hit", "last_line_hit",
                                      "vocal_sung_pct", "max_rest_max", "cer_clean", "wer_clean")]
        lines.append(f"| {group} | {s['n']} | " + " | ".join(values) + " |")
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
    result = dict(tables, status=status, utc=utc(), arm_name=args.arm_name, data_dir=str(args.data_dir),
                  audio={arm: ev.summary(renders, "audio")}, T4={arm: ev.summary(screens, "t4")},
                  flacs=flacs, screened=screened, model=ev.MODEL, decoder=ev.DECODER,
                  lyric_raw=ev.lyric_means(raw), lyric_clean=ev.lyric_means(clean),
                  coverage=coverage, coverage_summary=groups)
    save_text(out / "eval_summary.md", markdown(result))
    save(out / "summary.json", result)
    print(utc(), status, args.arm_name, result["best_epoch"], flacs, "FLACs", flush=True)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--arm-name", required=True)
    parser.add_argument("--data-dir", type=Path, default=DATA / "clean_bo6")
    parser.add_argument("--unclocked", action="store_true")
    args = parser.parse_args(argv)
    if Path(args.arm_name).name != args.arm_name or args.arm_name in ("", ".", ".."):
        parser.error("expected a single arm name")
    return args


if __name__ == "__main__":
    run(parse_args())
