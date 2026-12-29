"""R12 batched graph sampling with Guard-v12 / Guard-v12-Flex and `% [end=XXs]` cue support."""
from __future__ import annotations

from dataclasses import replace
import time

import r12_common  # noqa: F401
from r12_common import (
    R12_ANY_CUE_RE,
    aesthetic_bo_score_r12,
    aesthetic_bo_score_v11,
    interlude_count,
    last_bar_has_vocal,
    max_consec_repeat_blocks,
    outro_stats,
    strip_r12_text_only,
    vocal_motif_loops,
)
from r12_guard import GuardV12, GuardV12Flex, VALID_R12_MODES
import duration_planner as dp
from r11_decode import FORCED_BUDGET
from r11_flex_eval import aesthetic_bo_score_flex, polish_bpm_flex
from r4_decode import fast_sample_abc, make_abc_allowed_mask, polish
from r4_protocol import describe as r4_describe, prompt_ids, tokenizer

DURATION_PROMPT_MODES = (
    "prompt_only",
    "prompt_guard_v9",
    "r11_clock_only",
    "r11_guard_v9",
    "r12_clock_only",
    "r12_guard_v12",
)
PASSIVE_CLOCK_MODES = ("r11_clock_only", "r12_clock_only")


def describe_r12(text: str, truncated: bool = False, **info) -> dict:
    clean = strip_r12_text_only(text)
    row = r4_describe(clean, truncated, **info)
    row["raw_abc"] = text
    row["stripped_abc"] = clean
    if row["abc_valid"] and R12_ANY_CUE_RE.search(clean):
        row["abc_valid"] = False
        row["error"] = "unstripped R12 cue"
    return row


def symbolic_batch_r12(
    model,
    prompts: list[dict],
    mode: str,
    flex: bool = False,
    progress=None,
    use_section_guard: bool = True,
    fuse_projections: bool = True,
    track_nll: bool = True,
) -> list[dict]:
    import torch
    from torch.nn import functional as F
    from yue2.batching import BatchGraphAR
    from yue2.cuda_graph import GraphAR

    if mode not in (*VALID_R12_MODES, "prompt_only"):
        raise ValueError(f"Unsupported R12 decode mode: {mode!r}")
    start = time.monotonic()
    tok = tokenizer()
    duration_prompt = mode in DURATION_PROMPT_MODES
    prefixes = [prompt_ids(p, tok, duration_prompt) for p in prompts]
    unmasked = replace(dp.ABC, min_tokens=0)
    sampling = unmasked if mode in ("prompt_only", *PASSIVE_CLOCK_MODES) else dp.ABC
    limit = sampling.max_tokens
    capacity = limit + FORCED_BUDGET
    n, _ = dp.admit(model, prefixes, capacity)
    if not 0 < n <= len(prompts):
        raise RuntimeError("invalid AR admission size")
    prompts, prefixes = prompts[:n], prefixes[:n]

    guard_cls = GuardV12Flex if flex else GuardV12
    guards = []
    for p in prompts:
        if mode == "prompt_only":
            g = guard_cls(p["target_s"], "nat_clean", p["lyrics"], style=p.get("style"), use_section_guard=False)
            g.guarded = False
        else:
            g = guard_cls(
                p["target_s"],
                mode,
                p["lyrics"],
                style=p.get("style"),
                use_section_guard=use_section_guard,
                max_forced_tokens=FORCED_BUDGET - 32,
            )
        guards.append(g)

    random = [torch.Generator(device="cuda").manual_seed(p["seed"]) for p in prompts]
    sequences: list[list[int]] = [[] for _ in prompts]
    forced_tokens = [0] * n
    stops: list[str | None] = [None] * n
    pieces: dict[int, str] = {}
    suffixes: dict[str, list[int]] = {}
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
                pending: dict[int, tuple[int, list[int]]] = {}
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
                        if (
                            forced_tokens[i] + len(ids) > g.max_forced_tokens
                            or pos + len(ids) + limit - step - 1 > graph.capacity
                        ):
                            g.error = "forced_token_budget_exceeded"
                            g.ready = False
                        else:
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
    allow_polish = mode not in ("nat_clean", "prompt_only", *PASSIVE_CLOCK_MODES)
    for i, p in enumerate(prompts):
        ids, g, forced, stop = sequences[i], guards[i], forced_tokens[i], stops[i]
        row = describe_r12(tok.decode(ids), stop is None, **g.report(), forced_tokens=forced, tokens=len(ids))
        if allow_polish and row["abc_valid"]:
            polished = bool(polish_bpm_flex(row, p["target_s"]) if flex else polish(row, p["target_s"]))
        else:
            polished = False
        row["bpm_polished"] = polished
        row["intervention"] = polished or g.outro_source == "injected" or stop == "aligned_abc_end"
        row["mean_base_nll"] = sums[i] / counts[i] if (track_nll and counts[i]) else None
        abc = row.get("stripped_abc") or ""
        os_info = outro_stats(abc) if row["abc_valid"] else {"has_outro": False, "outro_bars": 0, "outro_vocal_bars": 0, "sec_after_outro": False}
        m1, m2 = vocal_motif_loops(abc) if row["abc_valid"] else (0, 0)
        row.update(
            sec_after_outro=os_info["sec_after_outro"],
            outro_bars=os_info["outro_bars"],
            outro_vocal_bars=os_info["outro_vocal_bars"],
            last_bar_has_vocal=last_bar_has_vocal(abc) if row["abc_valid"] else False,
            interlude_count=interlude_count(abc) if row["abc_valid"] else 0,
            max_consec_repeat_blocks=max_consec_repeat_blocks(abc) if row["abc_valid"] else 0,
            vocal_motif_1bar_max=m1,
            vocal_motif_2bar_max=m2,
        )
        row["aesthetic_bo_score_v11"] = aesthetic_bo_score_v11(p, row)
        row["aesthetic_bo_score_flex"] = aesthetic_bo_score_flex(p, row)
        row["aesthetic_bo_score_r12"] = aesthetic_bo_score_r12(p, row, flex=flex)
        result.append(row)
    return result
