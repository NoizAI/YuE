"""Evaluate one R5 run on the single visible CUDA device."""
import argparse
import gc
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import fmean

from r5_common import BUCKETS, PROMPTS, Progress, read, rows, save, utc
from r5_decode import symbolic_batch
from r5_gen_data import vocal_quality
from r5_guard import closing
import duration_planner as dp
import r4_audio
from r4_eval import EPOCHS, audit, fields, measures, probe, response, summary
from r4_lyric_eval import MODEL, distance, load, units
from r4_protocol import tokenizer

BASE = "Base-Guard-v4"
SPECIAL = ("149073-45", "77758-75")
GROUPS = ("qq_heldout", "rich_ood")
DECODER = "whisper_native_longform_v1"


def cohort(song_id):
    return "rich_ood" if song_id.startswith("story-") else "qq_heldout"


def release_cuda():
    import torch
    gc.collect()
    torch.cuda.empty_cache()


def model_for(run_dir, epoch):
    from peft import PeftModel
    release_cuda()
    path = run_dir / "checkpoints" / epoch
    return dp.merge(PeftModel.from_pretrained(dp.base_model(), str(path), local_files_only=True).eval())


def probe_batches(data_dir):
    from r4_train_lora import batches, encode
    items = [encode(r) for r in rows(data_dir / "val.jsonl") if r["zero_prefix"]]
    end = tokenizer().encode(closing(0))
    if not items or not all(ids[-len(end)-1:-1].tolist() == end and ids[-1] == dp.ABC_END
                            and kind[-1] == 3 for ids, _, kind, _ in items):
        raise ValueError("expected validation examples ending in closing(0) and ABC_END")
    return batches(items, 0)


def plans(model, prompts, mode, arm, path, progress):
    result = []
    while len(result) < len(prompts):
        chunk = prompts[len(result):len(result)+12]
        progress.update(operation=path.stem, batch_size=len(chunk), arm_completed=len(result))
        generated = symbolic_batch(model, chunk, mode, progress, use_section_guard=True)
        if not 0 < len(generated) <= len(chunk):
            raise RuntimeError("invalid symbolic batch size")
        for p, row in zip(chunk, generated):
            info = fields(dict(p, group=cohort(p["id"])))
            metrics = audit(p, row)
            metrics["max_consec_sung_rest"] = (vocal_quality(row["stripped_abc"])["max_consec_sung_rest"]
                                               if row["abc_valid"] else None)
            result.append({**info, **row, **metrics, "arm": arm})
        save(path, result)
        progress.update(progress.n+len(generated), arm_completed=len(result),
                        abc_valid=sum(r["abc_valid"] for r in result))
    return result


def symbolic_metrics(items):
    rests = [r["max_consec_sung_rest"] for r in items if r["abc_valid"]]
    return {**summary(items), **measures(items), "max_consec_sung_rest": max(rests, default=None),
            "mean_max_consec_sung_rest": fmean(rests) if rests else None}


def epoch_rank(score):
    return (-score["within_5s_all"], -score["abc_valid_rate"],
            score["MAE_s"] if score["MAE_s"] is not None else float("inf"))


def symbolic_eval(args, panel):
    out = args.run_dir
    t1, t3 = args.arm_name + "-T1", args.arm_name + "-T3"
    main = [p for p in panel if not p["is_pair"]]
    pairs = [p for p in panel if p["is_pair"]]
    if (len(main), len(pairs), len({p["id"] for p in panel})) != (24, 12, 36):
        raise ValueError("expected 24 main prompts and 12 matched prompts with distinct IDs")
    total = len(EPOCHS)*len(main) + len(pairs) + len(panel) + len(main) + len(panel)*args.eval_base_v4
    progress = Progress("eval", total, path=out / "progress.json")
    progress.update(operation="prepare closing probe")
    batches = probe_batches(args.data_dir)
    probes, sweep, cached = {}, {}, {}
    for epoch in EPOCHS:
        progress.update(operation="load " + epoch)
        model = model_for(out, epoch)
        progress.update(operation="closing probe " + epoch)
        probes[epoch] = probe(model, batches)
        save(out / "probe.json", probes)
        cached[epoch] = plans(model, main, "clock_only", t1, out / f"sweep_{epoch}.json", progress)
        sweep[epoch] = symbolic_metrics(cached[epoch])
        save(out / "sweep.json", sweep)
        print(utc(), epoch, probes[epoch], sweep[epoch], flush=True)
        if epoch != EPOCHS[-1]:
            del model
    del batches
    best = min(sweep, key=lambda e: epoch_rank(sweep[e]))
    progress.update(operation="load best", best_epoch=best)
    if best != EPOCHS[-1]:
        del model
        model = model_for(out, best)
    # Preserve panel order and reuse the exact T1 samples that determined selection.
    extra = plans(model, pairs, "clock_only", t1, out / f"{t1}_pairs.json", progress)
    by_id = {r["id"]: r for r in cached[best] + extra}
    scores = {t1: [by_id[p["id"]] for p in panel]}
    save(out / f"{t1}.json", scores[t1])
    scores[t3] = plans(model, panel, "r5_guard_v1", t3, out / f"{t3}.json", progress)
    v2 = t3 + "-v2guard"
    scores[v2] = plans(model, main, "base_guard_v2", v2, out / f"{v2}.json", progress)
    del model
    release_cuda()
    if args.eval_base_v4:
        progress.update(operation="load frozen base")
        scores[BASE] = plans(dp.base_model(), panel, "base_guard_v4", BASE, out / f"{BASE}.json", progress)
        release_cuda()
    tables = dict(best_epoch=best, probe=probes, sweep=sweep, symbolic={}, full_panel={},
                  by_group={}, by_bucket={}, pairs={}, audits={}, scores={})
    audit_keys = ("abc_valid", "error", "guard_error", "end_reason", "target_s", "T_abc",
                  "abc_sections", "lyric_sections", "section_alignment", "motif_repetition",
                  "repeated_vocal_bars", "vocal_bars", "max_consec_sung_rest", "meter_switches",
                  "rest_ratio", "terminal_empty_bars")
    for arm, items in scores.items():
        main_rows = [r for r in items if not r["is_pair"]]
        tables["scores"][arm] = arm + ".json"
        if len(items) == len(panel):
            tables["pairs"][arm] = response(items)
            tables["full_panel"][arm] = dict(symbolic_metrics(items),
                                               pair_slope=tables["pairs"][arm]["mean_slope"])
        tables["symbolic"][arm] = {**symbolic_metrics(main_rows),
                                   "pair_slope": tables["pairs"].get(arm, {}).get("mean_slope")}
        tables["audits"][arm] = {r["id"]: {k: r.get(k) for k in audit_keys}
                                 for r in main_rows if r["id"] in SPECIAL}
        tables["by_group"][arm] = {g: symbolic_metrics(group) for g in GROUPS
                                   if (group := [r for r in main_rows if cohort(r["id"]) == g])}
        tables["by_bucket"][arm] = {str(b): symbolic_metrics(group) for b in BUCKETS
                                    if (group := [r for r in main_rows if r["target_s"] == b])}
    save(out / "symbolic_summary.json", tables)
    progress.update(operation="symbolic complete")
    return tables, scores[t3]


def render_jobs(pipe, jobs, out, progress):
    """Run both semantic paths on the same native plans, including all misses in the denominator."""
    from yue2.pipeline import ARResult, SemanticResult
    from yue2.protocol import CODEC_OFFSET
    from yue2.storage import identity

    normal, screens, valid = [], [], []
    sampling = pipe.generation_config.semantic
    for p, row in jobs:
        reason = None
        if not row["abc_valid"] or row["truncated"]:
            reason = row.get("error") or "invalid plan"
        else:
            if re.search(r"% \[(?:left=|budget:)", row["stripped_abc"]):
                raise ValueError("unstripped ABC clock")
            try:
                request = dp.SongRequest(style=p["style"], lyrics=p["lyrics"], id=p["id"],
                                         seed=p["seed"], abc=row["stripped_abc"])
                valid.append((row, pipe.plan(request=request)))
            except ValueError as exc:
                reason = str(exc)[:500]
        if reason is not None:
            miss = dict(r4_audio.metadata(row), error=reason, truncated=row["truncated"])
            normal.append(dict(miss, rendered=False))
            screens.append(dict(miss, screened=False))

    def record(result):
        normal.append(result)
        save(out / "renders.json", normal)
        progress.update(len(normal), rendered=sum(x["rendered"] for x in normal))

    if valid:
        model = pipe._load_model()
    cursor = 0
    while cursor < len(valid):
        batch = valid[cursor:cursor+8]
        prefixes = [plan.prefix for _, plan in batch]
        n, _ = dp.admit(model, prefixes, sampling.max_tokens)
        batch = batch[:n]
        progress.update(len(normal), operation="semantic", batch_size=n)
        started = time.perf_counter()
        raw = dp.native_rows(model, prefixes[:n], sampling, [p.request.seed for _, p in batch],
                             "semantic", progress.tick)
        tasks = []
        for (row, plan), (ids, timing, truncated) in zip(batch, raw, strict=True):
            if not ids or truncated:
                record(dict(r4_audio.metadata(row), rendered=False, truncated=truncated,
                            error="semantic token limit" if truncated else "empty semantic output"))
                continue
            sem = SemanticResult(plan, [t-CODEC_OFFSET for t in ids], timing, truncated)
            config = pipe.effective_config(plan.request)
            uid = identity(dict(request=plan.request.to_dict(), config=config, weights=pipe.weights))
            tasks.append((row, ARResult(sem, config, uid, started)))
        # Each evaluator is a separate process. Scope the R4 render destination
        # to this run while reusing its NAR batching, FLAC encoding and checks.
        original = r4_audio.OUT
        try:
            r4_audio.OUT = out
            r4_audio.decode(pipe, tasks, progress, record)
        finally:
            r4_audio.OUT = original
        cursor += n
    save(out / "renders.json", normal)
    cursor = 0
    while cursor < len(valid):
        batch = valid[cursor:cursor+8]
        prefixes = [plan.prefix for _, plan in batch]
        limit = 1 + max(r4_audio.frame_limits(row["T_abc"])[1] for row, _ in batch)
        n, _ = dp.admit(model, prefixes, limit)
        assigned = [row for row, _ in batch[:n]]
        progress.update(len(jobs)+len(screens), operation="semantic_T4", batch_size=n)
        result = r4_audio.guarded_rows(model, assigned, prefixes[:n], "t4", limit, progress, sampling)
        for row, screen in zip(assigned, result, strict=True):
            screens.append({**r4_audio.metadata(row), **screen})
        save(out / "t4.json", screens)
        cursor += n
    save(out / "t4.json", screens)
    progress.update(len(normal)+len(screens), operation="audio complete",
                    rendered=sum(r["rendered"] for r in normal), screened=sum(r["screened"] for r in screens))
    return normal, screens


def audio_eval(out, panel, generated):
    assigned = {p["id"]: p for p in panel if p["render_audio"] and not p["is_pair"]}
    if len(assigned) != 12:
        raise ValueError("expected 12 non-pair audio requests")
    by_id = {r["id"]: r for r in generated}
    jobs = [(p, by_id[i]) for i, p in assigned.items()]
    jobs.sort(key=lambda item: item[1].get("T_abc", float("inf")))
    progress = Progress("audio", 2*len(jobs), "renders", path=out / "progress.json")
    with dp.clean_pipeline() as pipe:
        normal, screens = render_jobs(pipe, jobs, out, progress)
    for results in (normal, screens):
        if len(results) != len(assigned) or {r["id"] for r in results} != assigned.keys():
            raise RuntimeError("incomplete audio or T4 accounting")
    return normal, screens


def clean_hallucinations(text):
    text = re.sub(r"(?:作?[词曲]{1,2}\s*李宗盛\s*)+", "", text)
    return re.sub(r"Zither\s+Harp", "", text, flags=re.I).strip()


def lyric_score(prompt, transcript, lang):
    ref = units(prompt["lyrics"], lang)
    if not ref:
        raise ValueError(f"empty lyric reference for {prompt['id']}")
    errors = distance(ref, units(transcript, lang))
    return dict(language=lang, metric="cer" if lang == "zh" else "wer", errors=errors,
                reference=len(ref), rate=errors/len(ref), transcript=transcript)


def lyric_means(scores):
    result = {}
    for group in ("ALL", *GROUPS):
        entries = [v for i, v in scores.items() if group == "ALL" or cohort(i) == group]
        result[group] = {"n": len(entries)}
        for metric in ("cer", "wer"):
            rates = [e["rate"] for e in entries if e["metric"] == metric]
            result[group][metric] = fmean(rates) if rates else None
            result[group]["n_" + metric] = len(rates)
    return result


def transcribe(out, panel, renders):
    files = {r["id"]: out / r["path"] for r in renders if r["rendered"]}
    progress = Progress("lyric_eval", len(files), path=out / "progress.json")
    raw, clean = {}, {}
    if files:
        import torch
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
        processor = AutoProcessor.from_pretrained(MODEL)
        model = AutoModelForSpeechSeq2Seq.from_pretrained(
            MODEL, dtype=torch.float16, low_cpu_mem_usage=True
        ).to("cuda").eval()
        generation = dict(task="transcribe", return_timestamps=True, condition_on_prev_tokens=False,
                          compression_ratio_threshold=2.4, logprob_threshold=-1.0, no_speech_threshold=0.6,
                          temperature=(0.0, 0.2, 0.4, 0.6))
        with ThreadPoolExecutor(3) as decode:
            for language, lang in (("Mandarin", "zh"), ("English", "en")):
                prompts = [p for p in panel if p["id"] in files and p["language"] == language]
                waves = decode.map(load, [files[p["id"]] for p in prompts])
                for p, w in zip(prompts, waves, strict=True):
                    i = p["id"]
                    progress.update(operation="transcribe", item=i)
                    inp = processor(w["array"], sampling_rate=16000, return_tensors="pt",
                                    return_attention_mask=True, truncation=False, padding="longest")
                    extra = {"language": lang}
                    if lang == "zh":
                        extra["prompt_ids"] = processor.get_prompt_ids(
                            "以下是普通话的句子。", return_tensors="pt").to("cuda")
                    with torch.inference_mode():
                        pred = model.generate(inp.input_features.to("cuda", dtype=torch.float16),
                                              attention_mask=inp.attention_mask.to("cuda"),
                                              **generation, **extra)
                    text = processor.batch_decode(pred, skip_special_tokens=True)[0]
                    raw[i] = lyric_score(p, text, lang)
                    cleaned = clean_hallucinations(text)
                    clean[i] = raw[i] if cleaned == text else lyric_score(p, cleaned, lang)
                    save(out / "lyric_partial.json", dict(raw=raw, clean=clean))
                    progress.update(len(raw))
        if raw.keys() != files.keys():
            raise ValueError(f"unscored audio languages for {files.keys() - raw.keys()}")
    progress.update(operation="ASR complete")
    save(out / "lyric_eval.json", dict(model=MODEL, decoder=DECODER, utc=utc(), raw=raw, clean=clean))
    return raw, clean


def markdown(results):
    def table(data, columns):
        def fmt(value):
            return "—" if value is None else f"{value:.5g}"
        lines = ["| Run | " + " | ".join(columns) + " |", "|---|" + "---:|"*len(columns)]
        for name, row in data.items():
            lines.append(f"| {name} | " + " | ".join(fmt(row.get(key)) for key in columns.values()) + " |")
        return "\n".join(lines)

    basics = {"N": "n", "Valid": "n_valid", "≤5 s": "within_5s_all", "≤10%": "within_10pct_all",
              "MAE (s)": "MAE_s", "MAPE (%)": "MAPE_pct"}
    full = {**basics, "ABC valid": "abc_valid_rate", "Pair slope": "pair_slope",
            "Alignment": "section_alignment", "Motif repetition": "motif_repetition",
            "Longest sung rest (bars)": "max_consec_sung_rest", "Meter switches": "meter_switches",
            "Rest ratio": "rest_ratio", "Empty tail (bars)": "terminal_empty_bars"}
    asr = {f"{kind} / {group}": entry for kind in ("raw", "clean")
           for group, entry in results["lyric_" + kind].items()}
    parts = [f"# {results['arm_name']} evaluation", f"Status **{results['status']}**",
             f"Selected **{results['best_epoch']}** on 24 clock-only prompts.",
             "Hit rates include all requests. Invalid and missing results count as misses. "
             "MAE uses valid outputs. Lyric rates average per-song errors over rendered songs.",
             "## Epoch sweep", table(results["sweep"], full),
             "## Closing probe", table(results["probe"], {"Songs": "n", "P(ABC_END given 0q)": "mean_p_abc_end_given_0q"}),
             "## Main prompts", table(results["symbolic"], full),
             "## Full 36-prompt panel", table(results["full_panel"], full),
             "## Matched prompt response", table(results["pairs"], {"Pairs": "n", "Valid": "n_valid", "Mean slope": "mean_slope"}),
             "## Audio", table(results["audio"], {**basics, "Failed": "failed", "Drift (s)": "mean_abs_drift_s"}),
             "## T4 semantic screen", table(results["T4"], {**basics, "Forced end": "forced_music_end_rate"}),
             "## Whisper lyric errors", table(asr, {"Mandarin N": "n_cer", "CER": "cer", "English N": "n_wer", "WER": "wer"})]
    for i in SPECIAL:
        parts.append(f"## {i}")
        for arm, audits in results["audits"].items():
            if i not in audits:
                continue
            row = audits[i]
            sections = ", ".join(row["abc_sections"]) or "none"
            parts.append(f"**{arm}** generated {sections}. The end reason was `{row['end_reason']}`.")
            parts.append(table({i: row}, {"Target (s)": "target_s", "ABC (s)": "T_abc",
                                          "Alignment": "section_alignment", "Repetition": "motif_repetition",
                                          "Longest rest": "max_consec_sung_rest", "Meters": "meter_switches",
                                          "Rest ratio": "rest_ratio", "Empty tail": "terminal_empty_bars"}))
        song = results["lyric_audits"][i]
        if song["raw"]:
            parts.append(table(song, {"Reference units": "reference", "Errors": "errors",
                                      song["raw"]["metric"].upper(): "rate"}))
        else:
            parts.append("No rendered audio was available for transcription.")
    return "\n\n".join(parts) + "\n"


def run(args):
    import torch
    if torch.cuda.device_count() != 1:
        raise RuntimeError("the evaluator requires a single visible CUDA device")
    out = args.run_dir
    panel = read(PROMPTS)
    tables, generated = symbolic_eval(args, panel)
    arm = args.arm_name + "-T3"
    renders, screens = audio_eval(out, panel, generated)
    release_cuda()
    raw, clean = transcribe(out, panel, renders)
    result = dict(tables, status="ok", utc=utc(), arm_name=args.arm_name, data_dir=str(args.data_dir),
                  audio={arm: summary(renders, "audio")}, T4={arm: summary(screens, "t4")},
                  flacs=sum(r["rendered"] for r in renders), model=MODEL, decoder=DECODER,
                  lyric_raw=lyric_means(raw), lyric_clean=lyric_means(clean),
                  lyric_audits={i: dict(raw=raw.get(i), clean=clean.get(i)) for i in SPECIAL})
    tmp = out / f".eval_summary.{os.getpid()}.tmp"
    tmp.write_text(markdown(result), encoding="utf-8")
    tmp.replace(out / "eval_summary.md")
    save(out / "eval_summary.json", result)
    print(utc(), "evaluation complete", args.arm_name, result["best_epoch"], result["flacs"], flush=True)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--arm-name", required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--eval-base-v4", action="store_true")
    args = parser.parse_args(argv)
    if Path(args.arm_name).name != args.arm_name or args.arm_name in ("", ".", ".."):
        parser.error("expected a single arm name")
    return args


if __name__ == "__main__":
    run(parse_args())
