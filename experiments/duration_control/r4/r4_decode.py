"""YuE2 native sampling, batched graph decoding and incremental clock prefill."""
import math
import re
import time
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


def symbolic_batch(model, prompts, mode, progress, use_section_guard=True):
    import torch
    from yue2.batching import BatchGraphAR
    from yue2.cuda_graph import GraphAR
    from yue2.sampling import distribution

    patch_norm(model)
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
    with torch.inference_mode():
        graph = (BatchGraphAR if n > 1 else GraphAR)(model, prefixes, capacity)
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
                    filtered = distribution(scores, sampling, sequences[i], step, "abc")
                    active.append(i)
                    draws.append(torch.multinomial(filtered.softmax(-1), 1,
                                                   generator=random[i]).reshape(()))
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


def rms_forward(self, x):
    from torch.nn import functional as F
    import torch
    # torch's fused kernel rounds after x * inv. YuE2 rounds inv before the
    # product. Repair disagreements on device before applying the learned gain.
    fused = F.rms_norm(x, (x.shape[-1],), None, self.eps)
    inv = torch.rsqrt(x.float().square().mean(-1, keepdim=True) + self.eps)
    rounded = x * inv.to(x.dtype)
    return torch.where(fused == rounded, fused, rounded) * self.weight


def patch_norm(model):
    from types import MethodType
    from yue2.modeling_yue2 import RMSNorm
    if not getattr(model, "_r4_norm", False):
        for m in model.modules():
            if isinstance(m, RMSNorm):
                m.forward = MethodType(rms_forward, m)
        model._r4_norm = True
