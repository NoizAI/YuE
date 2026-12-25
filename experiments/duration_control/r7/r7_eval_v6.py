"""R7-D Guard-v6 (mid-song % intro ban) + note-density/anti-rep Bo2/Bo4 + T4 FLAC rendering."""
import argparse
import math
import re
import time
from pathlib import Path
from statistics import fmean

from r7_common import (
    PROMPTS, RUNS, Progress, bar_density, lyric_coverage, read, save, save_text, utc,
)
from r6_common import units
from r6_decode import symbolic_batch_with_nll
from r6_eval_run import REDIRECTS, coverage_report
from r4_guard import SUNG
import r4_audio
import r5_eval_run as ev
from r2_decode import frame_limits

_CHORD = re.compile(r'"[^"]*"')
_NOTE_OR_TIE = re.compile(r"[A-Ga-g][',]*\d*(-)?")
_SEC_HDR = re.compile(r"^%\s+([A-Za-z-]+)\b", re.M)


def vocal_note_count(abc):
    """Count distinct pitched vocal noteheads (excluding chord quotes and tied continuations)."""
    count = 0
    prev_tied = False
    for line in re.findall(r"^V: Vocal\n(?:(?:M|K):[^\n]+\n)*([^\n]+)", abc or "", re.M):
        clean = _CHORD.sub("", line)
        for m in _NOTE_OR_TIE.finditer(clean):
            if not prev_tied:
                count += 1
            prev_tied = bool(m.group(1))
    return count


def section_list(abc):
    return [s.lower().replace("prechorus", "pre-chorus") for s in _SEC_HDR.findall(abc or "")]


def has_midsong_intro(abc):
    secs = section_list(abc)
    return any(s == "intro" for s in secs[1:])


def missing_sung_sections(prompt, abc):
    req = {
        s.lower().replace("prechorus", "pre-chorus")
        for s in re.findall(r"\[\s*([a-zA-Z-]+)\s*\]", prompt.get("lyrics") or "")
    } & SUNG
    got = set(section_list(abc)) & SUNG
    return bool(req - got)


def est_syllables(prompt):
    lang = "zh" if prompt.get("language") == "Mandarin" else "en"
    n = len(units(prompt.get("lyrics") or "", lang))
    return max(1, n if lang == "zh" else round(1.35 * n))


def bo_score_v2(prompt, row):
    if not row.get("abc_valid") or row.get("truncated") or row.get("T_abc") is None:
        return 1e6
    abc = row.get("stripped_abc") or ""
    err_s = abs(row["T_abc"] - prompt["target_s"])
    mrep = row.get("motif_repetition") or 0.0
    sung = row.get("vocal_sung_pct") or 0.0
    rest = row.get("max_consec_sung_rest") or 0
    notes = row.get("vocal_note_count")
    if notes is None:
        notes = vocal_note_count(abc)
    ratio = notes / est_syllables(prompt)
    density_pen = max(0.0, 0.75 - ratio) * 15.0 + max(0.0, ratio - 2.2) * 4.0
    sec = row.get("section_alignment")
    sec_pen = 0.0 if sec is None or sec >= 0.99 else 2.0
    nll = row.get("mean_base_nll")
    nll_pen = (0.5 * nll) if nll is not None and math.isfinite(nll) else 0.0
    return (
        err_s * 2.0
        + max(0.0, mrep - 0.45) * 20.0
        + max(0.0, 0.55 - sung) * 25.0
        + max(0, rest - 2) * 3.0
        + density_pen
        + (6.0 if missing_sung_sections(prompt, abc) else 0.0)
        + (10.0 if has_midsong_intro(abc) else 0.0)
        + (0.0 if row.get("seen_outro") else 1.5)
        + sec_pen
        + nll_pen
    )


def enrich_row(prompt, raw_row, arm, k):
    info = ev.fields(dict(prompt, group=ev.cohort(prompt["id"])))
    metrics = ev.audit(prompt, raw_row)
    valid = raw_row["abc_valid"]
    vq = ev.vocal_quality(raw_row["stripped_abc"]) if valid else {}
    bars, sung, density = bar_density(raw_row["stripped_abc"]) if valid else (0, 0, 0.)
    notes = vocal_note_count(raw_row["stripped_abc"]) if valid else 0
    row = {
        **info, **raw_row, **metrics,
        "max_consec_sung_rest": vq.get("max_consec_sung_rest"),
        "vocal_total_bars": bars,
        "vocal_sung_bars": sung,
        "vocal_sung_pct": density,
        "vocal_note_count": notes,
        "note_syl_ratio": round(notes / est_syllables(prompt), 3) if valid else 0.0,
        "has_midsong_intro": has_midsong_intro(raw_row["stripped_abc"]) if valid else False,
        "missing_sung_sections": missing_sung_sections(prompt, raw_row["stripped_abc"]) if valid else True,
        "draw_k": k,
        "arm": arm,
    }
    row["bo_score_v2"] = bo_score_v2(prompt, row)
    return row


def t4_guarded_tokens(model, assigned, prefixes, limit, progress, sampling):
    """Run T4 semantic decoding and return both frame stats and raw codec token sequences."""
    import torch
    from yue2.batching import BatchGraphAR
    from yue2.cuda_graph import GraphAR
    from yue2.protocol import CODEC_OFFSET, MUSIC_END
    from yue2.sampling import distribution

    n = len(assigned)
    windows = [frame_limits(p["T_abc"]) for p in assigned]
    random = [torch.Generator(device="cuda").manual_seed(p["seed"]) for p in assigned]
    sequences = [[] for _ in assigned]
    stops = [None] * n
    start = time.monotonic()
    with torch.inference_mode():
        graph = (BatchGraphAR if n > 1 else GraphAR)(model, prefixes, limit)
        try:
            logits = graph.prefill()
            for step in range(limit):
                active, draws = [], []
                tokens = [0] * n
                for i in range(n):
                    if stops[i]:
                        continue
                    scores = logits[i:i + 1]
                    lo, hi = windows[i]
                    if step >= hi:
                        tokens[i] = MUSIC_END
                        stops[i] = "forced_music_end"
                        continue
                    if step < lo:
                        scores[:, MUSIC_END] = -torch.inf
                    filtered = distribution(scores, sampling, sequences[i], step, "semantic")
                    active.append(i)
                    draws.append(torch.multinomial(filtered.softmax(-1), 1, generator=random[i]).reshape(()))
                if not active:
                    break
                sampled = torch.stack(draws).tolist()
                for i, t in zip(active, sampled):
                    tokens[i] = t
                    if t == MUSIC_END:
                        stops[i] = "sampled_music_end"
                    else:
                        sequences[i].append(t)
                if progress:
                    progress.tokens += len(active)
                    if step % 64 == 0 and time.time() - progress.last >= 5:
                        progress.update(batch_size=n, active_rows=len(active), batch_step=step,
                                        batch_tok_s=sum(map(len, sequences)) / max(1e-3, time.monotonic() - start))
                if all(stops) or step + 1 == limit:
                    break
                if n > 1:
                    logits = graph.step_batch(torch.tensor(tokens, device=graph.device)[:, None])
                else:
                    logits = graph.step(tokens[0])
        finally:
            graph.close()
    wall = time.perf_counter() - start
    out = []
    for s, stop, (lo, hi) in zip(sequences, stops, windows):
        codec = [t - CODEC_OFFSET for t in s]
        out.append((codec, dict(
            semantic_frames=len(s), end_reason=stop, min_frames=lo, max_frames=hi,
            T_audio=(1920 * len(s) - 64) / 48000 if s else 0.0,
            truncated=not stop, screened=bool(stop and lo <= len(s) <= hi),
            wall_s=wall,
        )))
    return out


def t4_render_audio(out, panel, generated):
    """Render 12 non-pair audio songs directly through T4-bounded semantic decoding -> 48kHz stereo FLAC."""
    from yue2.pipeline import ARResult, SemanticResult
    from yue2.storage import identity
    import duration_planner as dp

    assigned = {p["id"]: p for p in panel if p["render_audio"] and not p["is_pair"]}
    by_id = {r["id"]: r for r in generated}
    jobs = sorted([(p, by_id[i]) for i, p in assigned.items()], key=lambda x: x[1].get("T_abc", float("inf")))
    progress = Progress("t4_audio", len(jobs), "renders", path=out / "progress.json")
    normal, valid = [], []
    with dp.clean_pipeline() as pipe:
        sampling = pipe.generation_config.semantic
        for p, row in jobs:
            reason = None
            if not row["abc_valid"] or row["truncated"]:
                reason = row.get("error") or "invalid plan"
            elif re.search(r"% \[(?:left=|budget:)", row["stripped_abc"]):
                reason = "unstripped ABC clock"
            else:
                try:
                    req = dp.SongRequest(style=p["style"], lyrics=p["lyrics"], id=p["id"],
                                         seed=p["seed"], abc=row["stripped_abc"])
                    valid.append((row, pipe.plan(request=req)))
                except ValueError as exc:
                    reason = str(exc)[:500]
            if reason is not None:
                normal.append(dict(r4_audio.metadata(row), rendered=False, screened=False, error=reason))

        def record(result):
            meta = result.get("_t4_meta", {})
            clean_res = {k: v for k, v in result.items() if k != "_t4_meta"}
            clean_res.update(meta)
            normal.append(clean_res)
            save(out / "renders.json", normal)
            progress.update(len(normal), rendered=sum(x.get("rendered", False) for x in normal))

        if valid:
            model = pipe._load_model()
        cursor = 0
        while cursor < len(valid):
            batch = valid[cursor:cursor + 8]
            prefixes = [plan.prefix for _, plan in batch]
            limit = 1 + max(frame_limits(row["T_abc"])[1] for row, _ in batch)
            n, _ = dp.admit(model, prefixes, limit)
            batch = batch[:n]
            progress.update(len(normal), operation="semantic_T4_render", batch_size=n)
            started = time.perf_counter()
            outs = t4_guarded_tokens(model, [r for r, _ in batch], prefixes[:n], limit, progress, sampling)
            tasks = []
            for (row, plan), (codec, meta) in zip(batch, outs, strict=True):
                if not codec or meta["truncated"]:
                    record(dict(r4_audio.metadata(row), rendered=False, screened=False,
                                truncated=meta["truncated"], error="empty/truncated T4 semantic"))
                    continue
                sem = SemanticResult(plan, codec, {"elapsed_s": meta["wall_s"]}, meta["truncated"])
                config = pipe.effective_config(plan.request)
                uid = identity(dict(request=plan.request.to_dict(), config=config, weights=pipe.weights))
                row_with_meta = dict(row)
                tasks.append((row_with_meta, ARResult(sem, config, uid, started), meta))
            original = r4_audio.OUT
            try:
                r4_audio.OUT = out
                def rec_wrap(res):
                    rid = res["id"]
                    m = next((mm for rr, _, mm in tasks if rr["id"] == rid), {})
                    res["end_reason"] = m.get("end_reason")
                    res["t4_end_reason"] = m.get("end_reason")
                    res["min_frames"] = m.get("min_frames")
                    res["max_frames"] = m.get("max_frames")
                    res["semantic_frames"] = m.get("semantic_frames")
                    res["screened"] = bool(res.get("rendered") and m.get("screened"))
                    record(res)
                r4_audio.decode(pipe, [(rr, ar) for rr, ar, _ in tasks], progress, rec_wrap)
            finally:
                r4_audio.OUT = original
            cursor += n
    save(out / "renders.json", normal)
    save(out / "t4.json", normal)
    return normal


def symbolic_summary(generated):
    metrics = ev.symbolic_metrics(generated)
    good = [r for r in generated if r["abc_valid"]]
    metrics["vocal_sung_pct"] = fmean(r["vocal_sung_pct"] for r in good) if good else None
    metrics["mean_note_syl_ratio"] = fmean(r["note_syl_ratio"] for r in good) if good else None
    metrics["midsong_intro_count"] = sum(bool(r.get("has_midsong_intro")) for r in good)
    metrics["missing_section_count"] = sum(bool(r.get("missing_sung_sections")) for r in good)
    metrics.update({k: sum(r.get(k, 0) for r in generated) for k in REDIRECTS})
    return metrics


def run(args):
    import torch
    if torch.cuda.device_count() != 1:
        raise RuntimeError("requires one visible GPU")
    panel = read(PROMPTS)
    if args.n1_t4_only:
        n1_path = args.out_root / "R7-D-v6-N1" / "R7-D-v6-N1.json"
        n1 = read(n1_path)
        n1_t4 = [dict(r, arm="R7-D-v6-N1-T4") for r in n1]
        out_dir = args.out_root / "R7-D-v6-N1-T4"
        out_dir.mkdir(parents=True, exist_ok=True)
        save(out_dir / "R7-D-v6-N1-T4.json", n1_t4)
        renders = t4_render_audio(out_dir, panel, n1_t4)
        ev.release_cuda()
        raw, clean = ev.transcribe(out_dir, panel, renders)
        save(out_dir / "lyric_clean_flat.json", clean)
        cov, grp = coverage_report(panel, n1_t4, raw, clean)
        flacs = sum(r["rendered"] for r in renders)
        res = dict(
            status="ok" if flacs == 12 else "partial", utc=utc(), arm="R7-D-v6-N1-T4",
            symbolic={"R7-D-v6-N1-T4": symbolic_summary(n1_t4)},
            audio={"R7-D-v6-N1-T4": ev.summary(renders, "audio")},
            T4={"R7-D-v6-N1-T4": ev.summary(renders, "t4")},
            flacs=flacs, lyric_clean=ev.lyric_means(clean),
            coverage=cov, coverage_summary=grp,
        )
        save(out_dir / "summary.json", res)
        print(utc(), "N1_T4_DONE:", res["status"], "flacs=", flacs,
              "sym=", res["symbolic"]["R7-D-v6-N1-T4"],
              "aud=", res["audio"]["R7-D-v6-N1-T4"],
              "t4=", res["T4"]["R7-D-v6-N1-T4"],
              "cov=", grp["ALL"], flush=True)
        return
    main_prompts = [p for p in panel if not p["is_pair"]]
    assert len(main_prompts) == 24

    t0 = time.monotonic()
    model = ev.model_for(args.model_dir, args.epoch)
    jobs = [(p, k, dict(p, seed=p["seed"] + 1000 * k)) for p in main_prompts for k in range(4)]
    progress = Progress("stage1_bo4", len(jobs), "draws", path=args.out_root / "progress_stage1.json")
    draws_by_id = {p["id"]: [] for p in main_prompts}
    cursor = 0
    while cursor < len(jobs):
        chunk = jobs[cursor:cursor + 12]
        out_rows = symbolic_batch_with_nll(
            model, [jp for _, _, jp in chunk], "prompt_guard_v5", progress,
            use_section_guard=True, fuse_projections=True, track_nll=True,
        )
        for (p, k, jp), rr in zip(chunk, out_rows):
            draws_by_id[p["id"]].append(enrich_row(p, rr, "R7-D-v6", k))
        cursor += len(out_rows)
        progress.update(cursor)
    stage1_s = round(time.monotonic() - t0, 1)
    del model
    ev.release_cuda()
    save(args.out_root / "all_bo4_draws.json", draws_by_id)
    print(utc(), f"STAGE1_BO4_DONE jobs={len(jobs)} elapsed_s={stage1_s} ({stage1_s/24:.1f}s/song)", flush=True)

    # Select N1, Bo2, Bo4
    n1 = [dict(draws_by_id[p["id"]][0], arm="R7-D-v6-N1") for p in main_prompts]
    bo2 = [dict(min(draws_by_id[p["id"]][:2], key=lambda r: r["bo_score_v2"]), arm="R7-D-v6-Bo2") for p in main_prompts]
    bo4 = [dict(min(draws_by_id[p["id"]], key=lambda r: r["bo_score_v2"]), arm="R7-D-v6-Bo4-T4") for p in main_prompts]

    # Save Bo2 symbolic
    bo2_dir = args.out_root / "R7-D-v6-Bo2"
    bo2_dir.mkdir(parents=True, exist_ok=True)
    save(bo2_dir / "R7-D-v6-Bo2.json", bo2)
    bo2_sym = symbolic_summary(bo2)
    save(bo2_dir / "summary.json", dict(
        status="ok", utc=utc(), arm="R7-D-v6-Bo2", stage1_s=stage1_s / 2,
        symbolic={"R7-D-v6-Bo2": bo2_sym},
    ))
    print(utc(), "BO2_SYM:", bo2_sym, flush=True)

    # N1 full eval (normal audio + T4 screen + Whisper)
    n1_dir = args.out_root / "R7-D-v6-N1"
    n1_dir.mkdir(parents=True, exist_ok=True)
    save(n1_dir / "R7-D-v6-N1.json", n1)
    n1_renders, n1_screens = ev.audio_eval(n1_dir, panel, n1)
    ev.release_cuda()
    n1_raw, n1_clean = ev.transcribe(n1_dir, panel, n1_renders)
    save(n1_dir / "lyric_clean_flat.json", n1_clean)
    n1_cov, n1_grp = coverage_report(panel, n1, n1_raw, n1_clean)
    n1_flacs = sum(r["rendered"] for r in n1_renders)
    n1_res = dict(
        status="ok" if n1_flacs == 12 else "partial", utc=utc(), arm="R7-D-v6-N1",
        stage1_s=stage1_s / 4, symbolic={"R7-D-v6-N1": symbolic_summary(n1)},
        audio={"R7-D-v6-N1": ev.summary(n1_renders, "audio")},
        T4={"R7-D-v6-N1": ev.summary(n1_screens, "t4")},
        flacs=n1_flacs, lyric_clean=ev.lyric_means(n1_clean),
        coverage=n1_cov, coverage_summary=n1_grp,
    )
    save(n1_dir / "summary.json", n1_res)
    print(utc(), "N1_DONE:", n1_res["status"], "flacs=", n1_flacs,
          "sym=", n1_res["symbolic"]["R7-D-v6-N1"],
          "aud=", n1_res["audio"]["R7-D-v6-N1"],
          "cov=", n1_grp["ALL"], flush=True)

    # Bo4-T4 full eval (T4-rendered FLACs + Whisper)
    bo4_dir = args.out_root / "R7-D-v6-Bo4-T4"
    bo4_dir.mkdir(parents=True, exist_ok=True)
    save(bo4_dir / "R7-D-v6-Bo4-T4.json", bo4)
    bo4_renders = t4_render_audio(bo4_dir, panel, bo4)
    ev.release_cuda()
    bo4_raw, bo4_clean = ev.transcribe(bo4_dir, panel, bo4_renders)
    save(bo4_dir / "lyric_clean_flat.json", bo4_clean)
    bo4_cov, bo4_grp = coverage_report(panel, bo4, bo4_raw, bo4_clean)
    bo4_flacs = sum(r["rendered"] for r in bo4_renders)
    bo4_res = dict(
        status="ok" if bo4_flacs == 12 else "partial", utc=utc(), arm="R7-D-v6-Bo4-T4",
        stage1_s=stage1_s, symbolic={"R7-D-v6-Bo4-T4": symbolic_summary(bo4)},
        audio={"R7-D-v6-Bo4-T4": ev.summary(bo4_renders, "audio")},
        T4={"R7-D-v6-Bo4-T4": ev.summary(bo4_renders, "t4")},
        flacs=bo4_flacs, lyric_clean=ev.lyric_means(bo4_clean),
        coverage=bo4_cov, coverage_summary=bo4_grp,
    )
    save(bo4_dir / "summary.json", bo4_res)
    print(utc(), "BO4_T4_DONE:", bo4_res["status"], "flacs=", bo4_flacs,
          "sym=", bo4_res["symbolic"]["R7-D-v6-Bo4-T4"],
          "aud=", bo4_res["audio"]["R7-D-v6-Bo4-T4"],
          "cov=", bo4_grp["ALL"], flush=True)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=RUNS / "R7-D")
    parser.add_argument("--epoch", default="epoch4")
    parser.add_argument("--out-root", type=Path, default=RUNS)
    parser.add_argument("--n1-t4-only", action="store_true",
                        help="Skip Stage-1/Bo4 and render T4-bounded 48kHz FLACs from existing R7-D-v6-N1.json.")
    return parser.parse_args(argv)


if __name__ == "__main__":
    run(parse_args())
