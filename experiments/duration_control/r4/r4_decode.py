"""YuE2 native sampling, batched graph decoding and lossless fast ABC sampling."""
import math
import re
import time
from collections import Counter
from dataclasses import replace

import r4_common
import duration_planner as dp
from r4_guard import R4ClockGuard
from r4_protocol import describe, prompt_ids, tokenizer


def polish(row, target_s):
    """Find the minimum residual over admissible integer quarter tempos."""
    original = row["bpm"]
    seconds = row["T_abc"]
    choices = range(math.ceil(95 * original / 100), 105 * original // 100 + 1)
    bpm = min(choices, key=lambda b: (abs(seconds*original/b-target_s), abs(b-original)))
    if bpm != original:
        text = re.sub(r"^Q:1/4=\d+", f"Q:1/4={bpm}", row["stripped_abc"], count=1, flags=re.M)
        score = dp.parse_abc(text)
        row.update(pre_polish_bpm=original, pre_polish_s=seconds, stripped_abc=text, bpm=score.bpm,
                   T_abc=float(score.voices["Ins"].time * 60 / score.bpm))
    return bpm != original


def make_abc_allowed_mask(vocab_size, device):
    import torch
    mask = torch.full((1, vocab_size), float("-inf"), dtype=torch.float32, device=device)
    mask[0, :dp.EOD] = 0.0
    mask[0, dp.ABC_END] = 0.0
    return mask


def fast_sample_abc(scores, sampling, history, step, generator, allowed_mask):
    """Exact lossless ABC sampling: sparse penalty + top-k-then-top-p (no 184k sort).

    Leaves ``scores`` unmodified when called on a shared CUDA Graph output view.
    Returns a scalar CUDA tensor token ID so the caller performs 1 sync per batch step.
    """
    import torch
    work = scores.float() + allowed_mask
    if step < sampling.min_tokens:
        work[0, dp.ABC_END] = -float("inf")
    if sampling.repetition_penalty != 1.0 and history:
        recent = history[-sampling.penalty_window:]
        counts = Counter(recent)
        ids = torch.tensor(list(counts.keys()), dtype=torch.long, device=work.device)
        freqs = torch.tensor(list(counts.values()), dtype=torch.float32, device=work.device)
        alpha = sampling.repetition_penalty ** freqs
        vals = work[0, ids]
        work[0, ids] = torch.where(vals < 0, vals * alpha, vals / alpha)
    if sampling.temperature == 0:
        return work.argmax(-1).reshape(())
    if sampling.temperature != 1:
        work = work / sampling.temperature
    k = min(sampling.top_k, work.shape[-1])
    thr = work.topk(k, dim=-1).values[0, -1]
    cand_idx = torch.nonzero(work[0] >= thr, as_tuple=True)[0]
    top_vals, order = work[0, cand_idx].sort(descending=True)
    top_idx = cand_idx.index_select(0, order)
    if sampling.top_p < 1:
        probs = top_vals.softmax(-1)
        removed = probs.cumsum(-1) - probs > sampling.top_p
        removed[:1] = False
        top_vals = top_vals.masked_fill(removed, -float("inf"))
    probs = top_vals.softmax(-1)
    draw = torch.multinomial(probs, 1, generator=generator)
    return top_idx.index_select(0, draw).reshape(())


def symbolic_batch(model, prompts, mode, progress, use_section_guard=True, fuse_projections=True):
    import torch
    from yue2.batching import BatchGraphAR
    from yue2.cuda_graph import GraphAR

    start = time.monotonic()
    tok = tokenizer()
    prefixes = [prompt_ids(p, tok, mode != "base_guard_v3") for p in prompts]
    # Keep the native 4096 draws separate from deterministic prefill. Allow
    # ABC_END at the first draw in T1, without the native minimum-length ban.
    sampling = replace(dp.ABC, min_tokens=0) if mode == "clock_only" else dp.ABC
    limit = sampling.max_tokens
    capacity = limit + (16 if mode == "base_guard_v3" else 6144)
    n, _ = dp.admit(model, prefixes, capacity)
    prompts, prefixes = prompts[:n], prefixes[:n]
    guards = [R4ClockGuard(p["target_s"], mode, p["lyrics"], use_section_guard) for p in prompts]
    random = [torch.Generator(device="cuda").manual_seed(p["seed"]) for p in prompts]
    sequences = [[] for _ in prompts]
    forced_tokens = [0]*n
    stops = [None]*n
    pieces = {}
    suffixes = {}
    allowed_mask = make_abc_allowed_mask(model.config.vocab_size, model.model.embed_tokens.weight.device)
    with torch.inference_mode():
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
                    scores = logits[i:i+1]
                    g = guards[i]
                    if g.force_end():
                        tokens[i] = dp.ABC_END
                        g.end_reason = stops[i] = "aligned_abc_end"
                        continue
                    if g.guarded:
                        g.mask(scores, step, limit)
                    draws.append(fast_sample_abc(scores, sampling, sequences[i], step, random[i], allowed_mask))
                    active.append(i)
                if not active:
                    break
                sampled = torch.stack(draws).tolist()
                for i, t in zip(active, sampled):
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
    for p, ids, g, forced, stop in zip(prompts, sequences, guards, forced_tokens, stops, strict=True):
        row = describe(tok.decode(ids), stop is None, **g.report(), forced_tokens=forced, tokens=len(ids))
        polished = bool(g.guarded and row["abc_valid"] and polish(row, p["target_s"]))
        row["bpm_polished"] = polished
        row["intervention"] = polished or g.outro_source == "injected" or stop == "aligned_abc_end"
        result.append(row)
    return result
