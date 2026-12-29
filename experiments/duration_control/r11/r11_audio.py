"""R11 Stage-2 T4 audio rendering: product-contract anchored window + 1.5s fadeout on forced cuts."""
from __future__ import annotations

import math
import re
import time

import numpy as np

import r11_common  # noqa: F401
from r11_common import Progress, R11_ANY_CUE_RE, save, t4_frame_limits_v11
import r4_audio


def apply_cosine_fadeout(audio: np.ndarray, sample_rate: int = 48000, fade_s: float = 1.5) -> np.ndarray:
    """Apply a smooth half-cosine fadeout on the last `fade_s` seconds (only for forced T4 cuts)."""
    n_fade = min(len(audio), int(round(sample_rate * fade_s)))
    if n_fade <= 1:
        return audio
    out = audio.copy()
    ramp = (0.5 * (1.0 + np.cos(np.linspace(0.0, math.pi, n_fade, dtype=np.float32))))
    if out.ndim == 2:
        out[-n_fade:] *= ramp[:, None]
    else:
        out[-n_fade:] *= ramp
    return out


def t4_guarded_tokens_v11(model, assigned, prefixes, limit, progress, sampling):
    import torch
    from yue2.batching import BatchGraphAR
    from yue2.cuda_graph import GraphAR
    from yue2.protocol import CODEC_OFFSET, MUSIC_END
    from yue2.sampling import distribution

    n = len(assigned)
    windows = [t4_frame_limits_v11(p["T_abc"], target_s=p.get("target_s")) for p in assigned]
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


def t4_render_audio_v11(out, panel, generated):
    """Render 12 audio songs with product-anchored T4 + 1.5s fadeout on forced cuts."""
    import soundfile as sf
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
            elif R11_ANY_CUE_RE.search(row["stripped_abc"]):
                reason = "unstripped ABC cue"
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
            limit = 1 + max(t4_frame_limits_v11(row["T_abc"], target_s=row.get("target_s"))[1] for row, _ in batch)
            n, _ = dp.admit(model, prefixes, limit)
            batch = batch[:n]
            progress.update(len(normal), operation="semantic_T4_render_v11", batch_size=n)
            started = time.perf_counter()
            outs = t4_guarded_tokens_v11(model, [r for r, _ in batch], prefixes[:n], limit, progress, sampling)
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
                    # Apply smooth 1.5s half-cosine fadeout ONLY when forced_music_end fired.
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
