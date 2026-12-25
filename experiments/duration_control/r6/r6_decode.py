"""R5 graph sampling with optional full-vocabulary, pre-mask Base likelihoods.

Only sampled draws count, including a sampled ABC_END. Forced clocks, injected
sections, aligned stops and post-decode BPM edits have no sampled likelihood.
"""
import time
from dataclasses import replace

import r6_common  # Register the verified R5, R4 and R2 modules.
import duration_planner as dp
from r2_guard import BaseBarGuardV2
from r4_decode import fast_sample_abc, make_abc_allowed_mask, polish
from r4_protocol import describe, prompt_ids, tokenizer
from r5_guard import R5ClockGuard


def symbolic_batch_with_nll(model, prompts, mode, progress=None, use_section_guard=True,
                            fuse_projections=True, track_nll=True):
    import torch
    from torch.nn import functional as F
    from yue2.batching import BatchGraphAR
    from yue2.cuda_graph import GraphAR

    start = time.monotonic()
    tok = tokenizer()
    if mode not in ("clock_only", "r5_guard_v1", "r5_guard_v2", "base_guard_v4", "base_guard_v5", "base_guard_v2",
                    "prompt_only", "prompt_guard_v5"):
        raise ValueError(mode)
    clocked = mode in ("clock_only", "r5_guard_v1", "r5_guard_v2")
    duration_prompt = clocked or mode in ("prompt_only", "prompt_guard_v5")
    prefixes = [prompt_ids(p, tok, duration_prompt) for p in prompts]
    # Keep the native 4096 draws separate from deterministic prefill. Allow
    # ABC_END at the first draw in T1, without the native minimum-length ban.
    unmasked = replace(dp.ABC, min_tokens=0)
    sampling = unmasked if mode in ("clock_only", "prompt_only") else dp.ABC
    limit = sampling.max_tokens
    capacity = limit + (6144 if clocked else 256)
    n, _ = dp.admit(model, prefixes, capacity)
    if not 0 < n <= len(prompts):
        raise RuntimeError("invalid AR admission size")
    prompts, prefixes = prompts[:n], prefixes[:n]
    guards = []
    for p in prompts:
        if mode == "base_guard_v2":
            g = BaseBarGuardV2(p["target_s"])
        elif mode == "prompt_guard_v5":
            g = R5ClockGuard(p["target_s"], "base_guard_v5", p["lyrics"], use_section_guard=use_section_guard)
        elif mode == "prompt_only":
            g = R5ClockGuard(p["target_s"], "clock_only", p["lyrics"], use_section_guard=use_section_guard)
            g.clocked = False
        else:
            g = R5ClockGuard(p["target_s"], mode, p["lyrics"], use_section_guard=use_section_guard)
        guards.append(g)
    random = [torch.Generator(device="cuda").manual_seed(p["seed"]) for p in prompts]
    sequences = [[] for _ in prompts]
    forced_tokens = [0]*n
    stops = [None]*n
    pieces = {}
    suffixes = {}
    allowed_mask = make_abc_allowed_mask(model.config.vocab_size, model.model.embed_tokens.weight.device)
    counts = [0] * n
    with torch.inference_mode():
        if track_nll:
            totals = torch.zeros(n, device=allowed_mask.device, dtype=torch.float32)
            previous = None
        graph_cls = BatchGraphAR if n > 1 else GraphAR
        graph = graph_cls(model, prefixes, capacity, fuse_projections=fuse_projections)
        try:
            logits = graph.prefill()
            for step in range(limit):
                active, draws = [], []
                tokens = [0]*n
                pending = {}
                for i in range(n):
                    if stops[i]:
                        continue
                    g = guards[i]
                    if g.force_end():
                        tokens[i] = dp.ABC_END
                        g.end_reason = stops[i] = "aligned_abc_end"
                        continue
                    active.append(i)
                if not active:
                    break
                if track_nll:
                    # Materialize independent log probabilities before even the first
                    # in-place guard mask. The active set only shrinks at song ends.
                    if active != previous:
                        indices = torch.tensor(active, device=logits.device)
                        previous = active
                    raw = logits if len(active) == n else logits.index_select(0, indices)
                    raw_lp = F.log_softmax(raw.float(), dim=-1)
                    del raw
                for i in active:
                    scores = logits[i:i+1]
                    g = guards[i]
                    if g.guarded:
                        g.mask(scores, step, limit)
                    # Release even an early header error before the native minimum length.
                    params = unmasked if g.error and mode != "base_guard_v2" else sampling
                    draws.append(fast_sample_abc(scores, params, sequences[i], step, random[i], allowed_mask))
                sampled = torch.stack(draws)
                if track_nll:
                    nll = -raw_lp.gather(1, sampled[:, None]).squeeze(1)
                    totals.index_add_(0, indices, nll)
                    del raw_lp
                for i, t in zip(active, sampled.tolist()):
                    counts[i] += 1
                    tokens[i] = t
                    g = guards[i]
                    if t == dp.ABC_END:
                        g.sampled_end(step, limit)
                        stops[i] = g.end_reason
                        continue
                    sequences[i].append(t)
                    if t not in pieces:
                        pieces[t] = tok.decode([t])
                    suffix = g.feed(pieces[t])
                    if suffix:
                        if suffix not in suffixes:
                            suffixes[suffix] = tok.encode(suffix)
                        ids = suffixes[suffix]
                        pos = len(prefixes[i]) + len(sequences[i])
                        if pos + len(ids) + limit - step - 1 > graph.capacity:
                            raise ValueError("forced prefill would exhaust graph capacity")
                        pending[i] = pos, ids
                        sequences[i].extend(ids)
                        forced_tokens[i] += len(ids)
                if progress:
                    progress.tokens += len(active)
                    if step % 32 == 0 and time.time()-progress.last >= 5:
                        progress.update(batch_size=n, active_rows=len(active),
                                        batch_step=step, batch_tok_s=sum(map(len, sequences)) /
                                        (time.monotonic()-start))
                if all(stops) or step+1 == limit:
                    break
                if n > 1:
                    logits = graph.step_batch(torch.tensor(tokens, device=graph.device)[:, None])
                else:
                    logits = graph.step(tokens[0])
                for i, (pos, ids) in pending.items():
                    logits[i].copy_(dp.inject(graph, i, pos, ids))
        finally:
            graph.close()
    result = []
    sums = totals.tolist() if track_nll else None
    for i, p in enumerate(prompts):
        ids, g, forced, stop = sequences[i], guards[i], forced_tokens[i], stops[i]
        row = describe(tok.decode(ids), stop is None, **g.report(), forced_tokens=forced, tokens=len(ids))
        polished = bool(g.guarded and row["abc_valid"] and polish(row, p["target_s"]))
        row["bpm_polished"] = polished
        row["intervention"] = polished or g.outro_source == "injected" or stop == "aligned_abc_end"
        row["mean_base_nll"] = sums[i] / counts[i] if track_nll and counts[i] else None
        result.append(row)
    return result
