"""Use the frozen Round 2 panel. Select only on the 24 unguarded main requests."""
import gc
import re
from collections import Counter
from statistics import fmean
from types import MethodType

from r4_common import BUCKETS, DATA, OUT, PROMPTS, R2, Progress, read, rows, save, utc
from r2_eval import fields, response, summary
from r4_decode import symbolic_batch
import duration_planner as dp

BASE, NOSEC = "Base-Guard-v3", "R4-LoRA-T3-NoSecGuard"
T1, T3 = "R4-LoRA-T1", "R4-LoRA-T3"
EPOCHS = ("epoch1", "epoch2", "epoch3")


def model_for(epoch):
    import torch
    from peft import PeftModel
    gc.collect()
    torch.cuda.empty_cache()
    return dp.merge(PeftModel.from_pretrained(dp.base_model(), str(OUT/"checkpoints"/epoch),
                                               local_files_only=True).eval())


def probe_batches():
    from r4_train_lora import batches, encode
    from r4_guard import closing
    from r4_protocol import tokenizer
    items = [encode(r) for r in rows(DATA/"val.jsonl") if r["zero_prefix"]]
    end = tokenizer().encode(closing(0))
    assert items and all(x[-len(end)-1:-1].tolist() == end and x[-1] == dp.ABC_END
                         and kind[-1] == 3 for x, w, kind, kl in items)
    return batches(items, 0)


def probe(model, batches):
    """Gather the last causal state before ABC_END in each independent segment."""
    import torch
    import plan_model as pm
    attns = [layer.self_attn for layer in model.model.layers]
    original = [a.forward for a in attns]
    probs = []
    try:
        for a in attns:
            a.forward = MethodType(pm.attention, a)
        with torch.inference_mode():
            for cpu in batches:
                batch = cpu.cuda()
                hidden = pm.hidden(model, batch)[0]
                logits = model.lm_head(hidden.index_select(0, batch.cu[1:]-2))
                probs.append(logits.float().softmax(-1)[:, dp.ABC_END])
            values = torch.cat(probs).tolist()
    finally:
        for a, f in zip(attns, original):
            a.forward = f
    return dict(n=len(values), mean_p_abc_end_given_0q=fmean(values),
                r2_range=[.0002, .0009], ratio_to_r2_high=fmean(values)/.0009)


def audit(p, row):
    from r4_guard import SUNG, section_names
    wanted = section_names(p["lyrics"]) & SUNG
    headers = [s.casefold().replace("prechorus","pre-chorus") for s in
               re.findall(r"^% +([A-Za-z-]+)", row["stripped_abc"], re.M)]
    sung = [x for x in headers if x in SUNG]
    matches = sum(x in wanted for x in sung)
    bars = []
    if row["abc_valid"]:
        for line in re.findall(r"^V: Vocal\n(?:(?:M|K):[^\n]+\n)*([^\n]+)", row["stripped_abc"], re.M):
            for raw in line.rstrip("|").split("|"):
                bar = raw.strip()
                if re.fullmatch(r"Z[2-4]", bar):
                    bars.extend(["Z"]*int(bar[1]))
                else:
                    bars.append(bar)
        assert len(bars) == row["bars"]
    repeated = len(bars)-len(set(bars))
    return dict(lyric_sections=sorted(wanted), abc_sections=headers, sung_count=len(sung),
                aligned=matches, section_alignment=matches/len(sung) if sung else None,
                repeated_vocal_bars=repeated, vocal_bars=len(bars),
                motif_repetition=repeated/len(bars) if bars else None)


def measures(items):
    good = [x for x in items if x["abc_valid"]]
    def ratio(n, d):
        total = sum(x[d] for x in good)
        return sum(x[n] for x in good)/total if total else None
    return dict(section_alignment=ratio("aligned", "sung_count"),
                motif_repetition=ratio("repeated_vocal_bars", "vocal_bars"))


def plans(model, prompts, arm, label, progress):
    mode = {T1: "clock_only", T3: "r4_guard_v2", NOSEC: "r4_guard_v2", BASE: "base_guard_v3"}[arm]
    path = OUT / (label+".json")
    result = read(path) if path.exists() else []
    assert [r["id"] for r in result] == [p["id"] for p in prompts[:len(result)]]
    progress.update(progress.n+len(result), operation=label)
    while len(result) < len(prompts):
        chunk = prompts[len(result):len(result)+12]
        progress.update(operation=label, batch_size=len(chunk))
        generated = symbolic_batch(model, chunk, mode, progress, use_section_guard=arm != NOSEC)
        assert 0 < len(generated) <= len(chunk)
        for p, row in zip(chunk, generated):
            result.append({**fields(p), **row, **audit(p, row), "arm": arm})
        save(path, result)
        progress.update(progress.n+len(generated), operation=label, arm_completed=len(result),
                        abc_valid=sum(r["abc_valid"] for r in result))
    return result


def run():
    panel = read(PROMPTS)
    main = [p for p in panel if not p["is_pair"]]
    pairs = [p for p in panel if p["is_pair"]]
    assert len(main) == 24 and len(pairs) == 12
    progress = Progress("eval", 3*len(main)+len(pairs)+3*len(panel))
    validation = read(OUT/"training.json")["validation"]
    sweep, cached = {}, {}
    probes = read(OUT/"probe.json") if (OUT/"probe.json").exists() else {}
    batches = probe_batches()
    for epoch in EPOCHS:
        progress.update(operation="load "+epoch)
        model = model_for(epoch)
        if epoch not in probes:
            probes[epoch] = probe(model, batches)
            print(utc(), "closing probe", epoch, probes[epoch], flush=True)
            save(OUT/"probe.json", probes)
        cached[epoch] = plans(model, main, T1, "sweep_"+epoch, progress)
        v = validation[len(sweep)]["val_loss_vanilla"]
        sweep[epoch] = dict(summary(cached[epoch]), **measures(cached[epoch]), val_loss_vanilla=v,
                            vanilla_drift=v-validation[0]["val_loss_vanilla"])
        save(OUT/"sweep.json", sweep)
        del model

    def rank(e):
        s = sweep[e]
        return (-s["within_5s_all"], -s["abc_valid_rate"],
                s["MAE_s"] if s["MAE_s"] is not None else float("inf"))

    best = min(sweep, key=rank)
    progress.update(operation="load best", best_epoch=best)
    model = model_for(best)
    t1 = cached[best] + plans(model, pairs, T1, T1+"_pairs", progress)
    save(OUT/(T1+".json"), t1)
    t3 = plans(model, panel, T3, T3, progress)
    nosec = plans(model, panel, NOSEC, NOSEC, progress)
    del model
    import torch
    gc.collect()
    torch.cuda.empty_cache()
    base = plans(dp.base_model(), panel, BASE, BASE, progress)
    tables = dict(audits={}, full_panel={}, sweep=sweep, best_epoch=best, probe=probes, symbolic={}, by_bucket={},
                  by_group={}, pairs={})
    for arm, scores in ((T1, t1), (T3, t3), (NOSEC, nosec), (BASE, base)):
        main = [r for r in scores if not r["is_pair"]]
        assert len(main) == 24 and len(scores) == 36
        tables["full_panel"][arm] = dict(summary(scores), **measures(scores))
        tables["audits"][arm] = {r["id"]: {k:r[k] for k in ("abc_sections", "lyric_sections",
            "section_alignment", "motif_repetition", "repeated_vocal_bars", "vocal_bars")}
            for r in scores if r["id"] in ("149073-45", "77758-75")}
        tables["pairs"][arm] = response(scores)
        tables["symbolic"][arm] = {**summary(main), **measures(main), "pair_slope": tables["pairs"][arm]["mean_slope"]}
        tables["by_bucket"][arm] = {str(b): summary([r for r in main if r["target_s"] == b])
                                    for b in BUCKETS}
        tables["by_group"][arm] = {g: summary([r for r in main if r["group"] == g])
                                   for g in ("qq_heldout", "rich_ood")}
    save(OUT/"symbolic_summary.json", tables)


def report(renders, t4):
    baseline = read(R2.parent/"r3/eval_results.json")
    tables = read(OUT/"symbolic_summary.json")
    assert baseline["status"] == "ok" and len(renders) == len(t4) == 24
    prev = baseline["comparison"]
    for k in ("symbolic", "by_group", "by_bucket", "pairs"):
        tables[k] = {**prev[k], **tables[k]}
    tables["audio"] = dict(prev["audio"])
    for arm in (BASE, T3):
        tables["audio"][arm] = summary([r for r in renders if r["arm"] == arm], "audio")
    tables["T4"] = dict(prev["T4"])
    for arm in (BASE, T3):
        tables["T4"][arm] = summary([r for r in t4 if r["arm"] == arm], "t4")
    comparison = {}
    for arm, score in tables["symbolic"].items():
        score["pair_slope"] = tables["pairs"][arm]["mean_slope"]
        comparison[arm] = {"symbolic": score, "audio": tables["audio"].get(arm)}
    for arm, score in tables["T4"].items():
        comparison[arm+"+T4"] = {"semantic_only": score}
    assert all(k in comparison for k in ("T0", "Base-Guard-v2", "R3-LoRA-T1", "R3-LoRA-T3", BASE, T1, T3, NOSEC))
    tables["side_by_side"] = comparison
    result = dict(status="ok", utc=utc(), comparison=tables, best_epoch=tables["best_epoch"],
                  baseline=str(R2.parent/"r3/eval_results.json"), metrics=baseline["metrics"],
                  audio=renders, semantic_only=t4, flacs=sum(bool(x["rendered"]) for x in renders),
                  scores={k: k+".json" for k in (T1, T3, NOSEC, BASE)})
    save(OUT/"eval_results.json", result)
    markdown(tables)


def markdown(tables):
    def val(x):
        return "—" if x is None else f"{x:.4g}"

    def table(data, columns):
        lines = ["| Arm | " + " | ".join(columns) + " |", "|---|"+"---:|"*len(columns)]
        for arm, r in data.items():
            lines.append("| "+arm+" | "+" | ".join(val(r.get(k)) for k in columns.values())+" |")
        return "\n".join(lines)
    basics = {"Valid": "n_valid", "N": "n", "≤5 s": "within_5s_all", "≤10%": "within_10pct_all",
              "MAE (s)": "MAE_s", "MAPE (%)": "MAPE_pct"}
    full = {**basics, "ABC valid": "abc_valid_rate", "Pair slope": "pair_slope",
            "Meter switches": "meter_switches", "Rest": "rest_ratio", "Empty tail": "terminal_empty_bars",
            "Section alignment": "section_alignment", "Vocal repeats": "motif_repetition"}
    parts = ["# YuE2 duration control, Round 4",
             f"Selected **{tables['best_epoch']}** by unguarded accuracy, ABC validity and MAE.",
             "Hit rates include every assigned request. Invalid, truncated and missing outputs count "
             "as misses. Error magnitudes use valid outputs. Pair slopes use valid matched pairs.",
             "## Clock-only sweep", table(tables["sweep"], {**basics, "Vanilla CE": "val_loss_vanilla", "Drift from epoch 1": "vanilla_drift", "Alignment": "section_alignment"}),
             "## Main symbolic results and matched responses", table(tables["symbolic"], full),
             "## Paired 48 kHz stereo FLAC", table(tables["audio"], basics),
             "## Stage 2 semantic screen", table({k+"+T4": v for k, v in tables["T4"].items()}, basics),
             "## Closing probe", "Round 2 had mean probabilities of 0.0002–0.0009.",
             table(tables["probe"], {"Songs": "n", "Mean P(ABC_END given 0q)": "mean_p_abc_end_given_0q"})]
    if "lyric_means" in tables:
        parts.extend(["## Whisper lyric fidelity", table(tables["lyric_means"], {"Mandarin CER": "cer", "English WER": "wer"})])
    (OUT/"eval_summary.md").write_text("\n\n".join(parts)+"\n")


if __name__ == "__main__":
    run()
