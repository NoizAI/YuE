"""Unified R12 evaluator: R11-E fixed/Flex-Bo4 re-eval, R12 arm sweep, and R12 Flex-Bo4 eval."""
from __future__ import annotations

import argparse
from pathlib import Path
import time

import r12_common  # noqa: F401
from r12_common import (
    CLEAN_V11,
    PROMPTS,
    Progress,
    R12_ANY_CUE_RE,
    product_metrics,
    read,
    save,
    t4_frame_limits_v11,
    transcribe_anti_loop,
    utc,
    with_independent_seeds,
)
from r12_decode import symbolic_batch_r12
from r11_audio import apply_cosine_fadeout
from r11_eval_arm import enrich_row_v11, epoch_rank_v11, needs_bo2_retry, symbolic_summary_v11
from r11_flex_eval import (
    aesthetic_bo_score_flex,
    flex_tol_s,
    product_metrics_flex,
    t4_frame_limits_flex,
)
from r6_eval_run import coverage_report, discover_epochs, training_info
import r5_eval_run as ev


def t4_guarded_tokens_r12(model, assigned, prefixes, limit, progress, sampling, flex: bool = False):
    import torch
    from yue2.batching import BatchGraphAR
    from yue2.cuda_graph import GraphAR
    from yue2.protocol import CODEC_OFFSET, MUSIC_END
    from yue2.sampling import distribution

    lim_fn = t4_frame_limits_flex if flex else t4_frame_limits_v11
    n = len(assigned)
    windows = [lim_fn(p["T_abc"], target_s=p.get("target_s")) for p in assigned]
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
                        progress.update(
                            batch_size=n,
                            active_rows=len(active),
                            batch_step=step,
                            batch_tok_s=sum(map(len, sequences)) / max(1e-3, time.monotonic() - start),
                        )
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
        out.append((
            codec,
            dict(
                semantic_frames=len(s),
                end_reason=stop,
                min_frames=lo,
                max_frames=hi,
                T_audio=(1920 * len(s) - 64) / 48000 if s else 0.0,
                truncated=not stop,
                screened=bool(stop and lo <= len(s) <= hi),
                wall_s=wall,
            ),
        ))
    return out


def t4_render_audio_r12(out: Path, panel: list[dict], generated: list[dict], flex: bool = False):
    import soundfile as sf
    from yue2.pipeline import ARResult, SemanticResult
    from yue2.storage import identity
    import duration_planner as dp
    import r4_audio

    lim_fn = t4_frame_limits_flex if flex else t4_frame_limits_v11
    assigned = {p["id"]: p for p in panel if p["render_audio"] and not p["is_pair"]}
    by_id = {r["id"]: r for r in generated}
    jobs = sorted([(p, by_id[i]) for i, p in assigned.items()], key=lambda x: x[1].get("T_abc", float("inf")))
    progress = Progress("t4_audio_r12_flex" if flex else "t4_audio_r12", len(jobs), "renders", path=out / "progress.json")
    normal, valid = [], []
    with dp.clean_pipeline() as pipe:
        sampling = pipe.generation_config.semantic
        for p, row in jobs:
            reason = None
            if not row["abc_valid"] or row["truncated"]:
                reason = row.get("error") or "invalid plan"
            elif R12_ANY_CUE_RE.search(row["stripped_abc"]):
                reason = "unstripped R12 ABC cue"
            else:
                try:
                    req = dp.SongRequest(
                        style=p["style"], lyrics=p["lyrics"], id=p["id"],
                        seed=p["seed"], abc=row["stripped_abc"],
                    )
                    valid.append((row, pipe.plan(request=req)))
                except ValueError as exc:
                    reason = str(exc)[:500]
            if reason is not None:
                normal.append(dict(r4_audio.metadata(row), rendered=False, screened=False, error=reason))

        def record(result):
            normal.append(result)
            save(out / "renders.json", normal)
            progress.update(len(normal), rendered=sum(x.get("rendered", False) for x in normal))

        if valid:
            model = pipe._load_model()
        cursor = 0
        while cursor < len(valid):
            batch = valid[cursor:cursor + 8]
            prefixes = [plan.prefix for _, plan in batch]
            limit = 1 + max(lim_fn(row["T_abc"], target_s=row.get("target_s"))[1] for row, _ in batch)
            n, _ = dp.admit(model, prefixes, limit)
            batch = batch[:n]
            progress.update(len(normal), operation="semantic_T4_render_r12", batch_size=n)
            started = time.perf_counter()
            outs = t4_guarded_tokens_r12(model, [r for r, _ in batch], prefixes[:n], limit, progress, sampling, flex=flex)
            tasks = []
            for (row, plan), (codec, meta) in zip(batch, outs, strict=True):
                if not codec or meta["truncated"]:
                    record(dict(
                        r4_audio.metadata(row), rendered=False, screened=False,
                        truncated=meta["truncated"], error="empty/truncated T4 semantic",
                    ))
                    continue
                sem = SemanticResult(plan, codec, {"elapsed_s": meta["wall_s"]}, meta["truncated"])
                config = pipe.effective_config(plan.request)
                uid = identity(dict(request=plan.request.to_dict(), config=config, weights=pipe.weights))
                tasks.append((dict(row), ARResult(sem, config, uid, started), meta))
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
                    res["fadeout_applied"] = False
                    if res.get("rendered") and m.get("end_reason") == "forced_music_end" and res.get("path"):
                        ap = out / res["path"]
                        try:
                            wav, sr = sf.read(ap, dtype="float32")
                            wav = apply_cosine_fadeout(wav, sample_rate=sr, fade_s=1.5)
                            sf.write(ap, wav, sr, format="FLAC", subtype="PCM_24")
                            res["fadeout_applied"] = True
                        except Exception:
                            pass
                    record(res)

                r4_audio.decode(pipe, [(rr, ar) for rr, ar, _ in tasks], progress, rec_wrap)
            finally:
                r4_audio.OUT = original
            cursor += n
    save(out / "renders.json", normal)
    save(out / "t4.json", normal)
    return normal


def render_and_score_r12(out_dir: Path, panel: list[dict], selected: list[dict], arm: str, extra_meta: dict, flex: bool = False):
    renders = t4_render_audio_r12(out_dir, panel, selected, flex=flex)
    ev.release_cuda()
    raw, clean = ev.transcribe(out_dir, panel, renders)
    save(out_dir / "lyric_clean_flat.json", clean)
    ev.release_cuda()
    raw_al, clean_al = transcribe_anti_loop(out_dir, panel, renders)
    save(out_dir / "lyric_anti_loop_flat.json", clean_al)
    ev.release_cuda()
    cov, grp = coverage_report(panel, selected, raw, clean)
    flacs = sum(r["rendered"] for r in renders)
    prod = product_metrics(selected, renders, cov)
    sym_m = symbolic_summary_v11(selected)
    extra = dict(extra_meta)
    if flex:
        prod_flex = product_metrics_flex(selected, renders, cov)
        sym_flex_ok = sum(
            bool(r.get("abc_valid")) and abs(float(r["T_abc"]) - float(r["target_s"])) <= flex_tol_s(r["target_s"])
            for r in selected
        )
        sym_m["within_flex_tol_rate"] = sym_flex_ok / max(1, len(selected))
        extra["product_flex"] = prod_flex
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
        lyric_anti_loop=ev.lyric_means(clean_al),
        coverage=cov,
        coverage_summary=grp,
        **extra,
    )
    save(out_dir / "summary.json", res)
    print(
        utc(), "R12_EVAL_DONE", arm, res["status"],
        "flacs=", flacs,
        "valid=", sym_m["n_valid"],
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


def sample_with_mode_r12(model, prompts, mode, arm, flex=False, progress=None, track_nll=False):
    out = []
    pos = 0
    while pos < len(prompts):
        chunk = prompts[pos:pos + 12]
        rows_out = symbolic_batch_r12(
            model, chunk, mode, flex=flex, progress=progress,
            use_section_guard=True, fuse_projections=True, track_nll=track_nll,
        )
        for p, r in zip(chunk, rows_out):
            row = enrich_row_v11(p, r, arm, 0)
            row["aesthetic_bo_score_flex"] = aesthetic_bo_score_flex(p, row)
            out.append(row)
        pos += len(rows_out)
        if progress:
            progress.update(progress.n + len(rows_out))
    return out


def _load_merged_ckpt(ckpt: Path):
    from peft import PeftModel
    return ev.dp.merge(PeftModel.from_pretrained(ev.dp.base_model(), str(ckpt), local_files_only=True).eval())


def run_r11e_eval(args):
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    panel = with_independent_seeds(read(PROMPTS))
    main = [p for p in panel if not p["is_pair"]]
    pairs = [p for p in panel if p["is_pair"]]
    model = _load_merged_ckpt(args.ckpt)

    if args.eval_kind == "v9_fixed":
        progress = Progress("r11e_v9_fixed", 2 * len(main) + len(pairs), "draws", path=out / "progress.json")
        r_t1 = sample_with_mode_r12(model, main, "r11_clock_only", args.arm_name + "-T1", flex=False, progress=progress, track_nll=False)
        r_t1_pairs = sample_with_mode_r12(model, pairs, "r11_clock_only", args.arm_name + "-T1", flex=False, progress=progress, track_nll=False)
        t1_slope = ev.response(r_t1 + r_t1_pairs)["mean_slope"]
        t1_m = dict(symbolic_summary_v11(r_t1), pair_slope=t1_slope)
        save(out / f"{args.arm_name}-T1.json", r_t1 + r_t1_pairs)

        r_t3 = sample_with_mode_r12(model, main, "r11_guard_v9", args.arm_name, flex=False, progress=progress, track_nll=True)
        draws_by_id = {r["id"]: [r] for r in r_t3}
        retry_ps = [p for p in main if needs_bo2_retry(draws_by_id[p["id"]][0])]
        if retry_ps:
            rjobs = [dict(p, seed=p["seed"] + 1000) for p in retry_ps]
            pos = 0
            while pos < len(rjobs):
                chunk = rjobs[pos:pos + 12]
                orig = retry_ps[pos:pos + len(chunk)]
                outs = symbolic_batch_r12(model, chunk, "r11_guard_v9", flex=False, progress=progress, track_nll=True)
                for p, r in zip(orig, outs):
                    row = enrich_row_v11(p, r, args.arm_name, 1)
                    row["aesthetic_bo_score_flex"] = aesthetic_bo_score_flex(p, row)
                    draws_by_id[p["id"]].append(row)
                pos += len(outs)
        del model
        ev.release_cuda()
        save(out / "all_draws.json", draws_by_id)
        selected = [min(draws_by_id[p["id"]], key=lambda r: r["aesthetic_bo_score_v11"]) for p in main]
        save(out / f"{args.arm_name}.json", selected)
        meta = dict(
            phase="phase1_r11e",
            eval_kind="v9_fixed",
            ckpt=str(args.ckpt),
            guard="v9_fixed",
            t1_summary=t1_m,
            t1_valid=t1_m["n_valid"],
            t1_MAE_s=t1_m["MAE_s"],
            t1_w5=t1_m["within_5s_all"],
            t1_w10pct=t1_m["within_10pct_all"],
            t1_slope=t1_slope,
            bo2_retries=len(retry_ps),
            mean_draws=(24 + len(retry_ps)) / 24.0,
        )
        return render_and_score_r12(out, panel, selected, args.arm_name, meta, flex=False)

    # v9_flex_bo4
    return _run_flex_bo4_common(model, args.arm_name, out, panel, main, "r11_guard_v9", args.ckpt, "phase1_r11e", "v9_flex_bo4")


def _run_flex_bo4_common(model, arm_name, out, panel, main, mode, ckpt, phase, eval_kind):
    n_draws = 4
    progress = Progress(eval_kind, len(main) * n_draws, "draws", path=out / "progress.json")
    draws_by_id = {p["id"]: [] for p in main}
    jobs = [(p, k, dict(p, seed=p["seed"] + 1000 * k)) for p in main for k in range(n_draws)]
    pos = 0
    while pos < len(jobs):
        chunk = jobs[pos:pos + 12]
        outs = symbolic_batch_r12(model, [x[2] for x in chunk], mode, flex=True, progress=progress, track_nll=True)
        for (p, k, _), r in zip(chunk, outs):
            row = enrich_row_v11(p, r, arm_name, k)
            row["aesthetic_bo_score_flex"] = aesthetic_bo_score_flex(p, row)
            draws_by_id[p["id"]].append(row)
        pos += len(outs)
        progress.update(pos)
    del model
    ev.release_cuda()
    save(out / "all_draws.json", draws_by_id)
    selected = [min(draws_by_id[p["id"]], key=lambda r: r["aesthetic_bo_score_flex"]) for p in main]
    save(out / f"{arm_name}.json", selected)
    meta = dict(
        phase=phase,
        eval_kind=eval_kind,
        ckpt=str(ckpt),
        guard="v12_flex_bo4" if mode == "r12_guard_v12" else "v9_flex_bo4",
        flex_rule="min(10s, 5%*target_s)",
        n_draws=n_draws,
        mean_draws=float(n_draws),
    )
    return render_and_score_r12(out, panel, selected, arm_name, meta, flex=True)


def run_r12_arm(args):
    out = args.run_dir
    panel = with_independent_seeds(read(PROMPTS))
    main = [p for p in panel if not p["is_pair"]]
    pairs = [p for p in panel if p["is_pair"]]
    epochs = discover_epochs(out)
    t1_mode = "r12_clock_only"
    t3_mode = "r12_guard_v12"
    t1_arm = args.arm_name + "-T1"
    t3_arm = args.arm_name + "-CBo2-T4"

    progress = Progress("eval", len(epochs) * 2 * len(main) + len(pairs), path=out / "progress.json")
    sweep, sampled_t1, sampled_t3 = {}, {}, {}
    for epoch in epochs:
        progress.update(operation="load " + epoch)
        model = ev.model_for(out, epoch)
        r_t1 = sample_with_mode_r12(model, main, t1_mode, t1_arm, flex=False, progress=progress, track_nll=False)
        r_t1_pairs = sample_with_mode_r12(model, pairs, t1_mode, t1_arm, flex=False, progress=progress, track_nll=False)
        t1_slope = ev.response(r_t1 + r_t1_pairs)["mean_slope"]
        t1_m = dict(symbolic_summary_v11(r_t1), pair_slope=t1_slope)
        r_t3 = sample_with_mode_r12(model, main, t3_mode, t3_arm, flex=False, progress=progress, track_nll=True)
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

    save(out / f"{t1_arm}.json", sampled_t1[best])

    draws_by_id = {r["id"]: [r] for r in sampled_t3[best]}
    retry_ps = [p for p in main if needs_bo2_retry(draws_by_id[p["id"]][0])]
    if retry_ps:
        rjobs = [dict(p, seed=p["seed"] + 1000) for p in retry_ps]
        pos = 0
        while pos < len(rjobs):
            chunk = rjobs[pos:pos + 12]
            orig = retry_ps[pos:pos + len(chunk)]
            outs = symbolic_batch_r12(model, chunk, t3_mode, flex=False, progress=progress, track_nll=True)
            for p, r in zip(orig, outs):
                row = enrich_row_v11(p, r, t3_arm, 1)
                row["aesthetic_bo_score_flex"] = aesthetic_bo_score_flex(p, row)
                draws_by_id[p["id"]].append(row)
            pos += len(outs)
    del model
    ev.release_cuda()
    save(out / "all_draws.json", draws_by_id)
    selected = [min(draws_by_id[p["id"]], key=lambda r: r["aesthetic_bo_score_v11"]) for p in main]
    save(out / f"{t3_arm}.json", selected)

    meta = dict(
        phase="phase2_r12",
        best_epoch=best,
        sweep=sweep,
        clocked=True,
        closing_syntax="end",
        guard="v12",
        t1_mode=t1_mode,
        t3_mode=t3_mode,
        t1_valid=sweep[best]["t1"]["n_valid"],
        t1_MAE_s=sweep[best]["t1"]["MAE_s"],
        t1_w5=sweep[best]["t1"]["within_5s_all"],
        t1_w10pct=sweep[best]["t1"]["within_10pct_all"],
        t1_slope=sweep[best]["t1_slope"],
        bo2_retries=len(retry_ps),
        mean_draws=(24 + len(retry_ps)) / 24.0,
        **training_info(out, best),
    )
    return render_and_score_r12(out, panel, selected, t3_arm, meta, flex=False)


def run_r12_flex_bo4(args):
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    panel = with_independent_seeds(read(PROMPTS))
    main = [p for p in panel if not p["is_pair"]]
    model = _load_merged_ckpt(args.ckpt)
    return _run_flex_bo4_common(model, args.arm_name, out, panel, main, "r12_guard_v12", args.ckpt, "phase3_flex", "r12_flex_bo4")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    r11e = sub.add_parser("r11e_eval")
    r11e.add_argument("--ckpt", type=Path, required=True)
    r11e.add_argument("--arm-name", required=True)
    r11e.add_argument("--eval-kind", choices=("v9_fixed", "v9_flex_bo4"), required=True)
    r11e.add_argument("--out-dir", type=Path, required=True)

    r12a = sub.add_parser("r12_arm")
    r12a.add_argument("--arm-name", required=True)
    r12a.add_argument("--run-dir", type=Path, required=True)
    r12a.add_argument("--data-dir", type=Path, default=CLEAN_V11)

    r12f = sub.add_parser("r12_flex_bo4")
    r12f.add_argument("--ckpt", type=Path, required=True)
    r12f.add_argument("--arm-name", required=True)
    r12f.add_argument("--out-dir", type=Path, required=True)

    args = p.parse_args()
    if args.cmd == "r11e_eval":
        run_r11e_eval(args)
    elif args.cmd == "r12_arm":
        run_r12_arm(args)
    else:
        run_r12_flex_bo4(args)


if __name__ == "__main__":
    main()
