"""R8 batched graph sampling with Guard-v7 and nat_clean modes plus optional Base NLL."""
import time
from dataclasses import replace

import r8_common  # noqa: F401
import duration_planner as dp
from r4_decode import fast_sample_abc, make_abc_allowed_mask, polish
from r4_protocol import describe, prompt_ids, tokenizer
from r5_guard import R5ClockGuard
from r8_guard import R8Guard

VALID_MODES = ("prompt_only", "nat_clean", "base_guard_v7", "prompt_guard_v7", "prompt_guard_v5")


def symbolic_batch_v8(model, prompts, mode, progress=None, use_section_guard=True,
                      fuse_projections=True, track_nll=True):
    import torch
    from torch.nn import functional as F
    from yue2.batching import BatchGraphAR
    from yue2.cuda_graph import GraphAR

    if mode not in VALID_MODES:
        raise ValueError(mode)
    start = time.monotonic()
    tok = tokenizer()
    duration_prompt = mode in ("prompt_only", "prompt_guard_v7", "prompt_guard_v5")
    prefixes = [prompt_ids(p, tok, duration_prompt) for p in prompts]
    unmasked = replace(dp.ABC, min_tokens=0)
    sampling = unmasked if mode == "prompt_only" else dp.ABC
    limit = sampling.max_tokens
    capacity = limit + 256
    n, _ = dp.admit(model, prefixes, capacity)
    if not 0 < n <= len(prompts):
        raise RuntimeError("invalid AR admission size")
    prompts, prefixes = prompts[:n], prefixes[:n]
    guards = []
    for p in prompts:
        if mode in ("nat_clean", "base_guard_v7", "prompt_guard_v7"):
            g = R8Guard(p["target_s"], mode, p["lyrics"], use_section_guard=use_section_guard)
        elif mode == "prompt_guard_v5":
            g = R5ClockGuard(p["target_s"], "base_guard_v5", p["lyrics"], use_section_guard=use_section_guard)
        else:
            g = R5ClockGuard(p["target_s"], "clock_only", p["lyrics"], use_section_guard=use_section_guard)
            g.clocked = False
        guards.append(g)
    random = [torch.Generator(device="cuda").manual_seed(p["seed"]) for p in prompts]
    sequences = [[] for _ in prompts]
    forced_tokens = [0] * n
    stops = [None] * n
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
                tokens = [0] * n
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
                    if active != previous:
                        indices = torch.tensor(active, device=logits.device)
                        previous = active
                    raw = logits if len(active) == n else logits.index_select(0, indices)
                    raw_lp = F.log_softmax(raw.float(), dim=-1)
                    del raw
                for i in active:
                    scores = logits[i:i + 1]
                    g = guards[i]
                    if g.guarded:
                        g.mask(scores, step, limit)
                    params = unmasked if g.error else sampling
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
                    if step % 32 == 0 and time.time() - progress.last >= 5:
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
                for i, (pos, ids) in pending.items():
                    logits[i].copy_(dp.inject(graph, i, pos, ids))
        finally:
            graph.close()
    result = []
    sums = totals.tolist() if track_nll else None
    for i, p in enumerate(prompts):
        ids, g, forced, stop = sequences[i], guards[i], forced_tokens[i], stops[i]
        row = describe(tok.decode(ids), stop is None, **g.report(), forced_tokens=forced, tokens=len(ids))
        do_polish = bool(mode != "nat_clean" and g.guarded and row["abc_valid"])
        polished = bool(do_polish and polish(row, p["target_s"]))
        row["bpm_polished"] = polished
        row["intervention"] = polished or g.outro_source == "injected" or stop == "aligned_abc_end"
        row["mean_base_nll"] = sums[i] / counts[i] if track_nll and counts[i] else None
        result.append(row)
    return result
