#!/usr/bin/env python3
"""Standalone Guard-v9-Flex (+-5%, cap 10s) 3-arm evaluator (zero edits to existing r11_* or src/yue2/*).

Compares the exact same 3 models under a flexible product duration contract:
  tol_s = min(10.0, 0.05 * target_s)
    45s -> 2.25s, 75s -> 3.75s, 105s -> 5.25s, 150s -> 7.50s, 210s -> 10.0s, 270s -> 10.0s

Key relaxations vs strict Guard-v9:
  1. Seconds-based beat budgets (no 24q/36q cap choking high-BPM tracks) with elastic BPM polish headroom.
  2. Lyric-first outro delay: when lyrics are incomplete, wait until remaining_s <= -0.5 * tol_s
     before injecting % outro (instead of cutting at R <= 8q).
  3. Deadband BPM polish: zero BPM warp when |T_abc - target_s| <= max(0.75, 0.65 * tol_s).
  4. Deadband aesthetic Bo score: inside +-0.85 * tol_s, picks purely by natural end, lyrics, and musicality.
  5. Product-anchored T4 window matching +-tol_s with 1.5s half-cosine fadeout ONLY on forced_music_end.
"""
from __future__ import annotations

import argparse
from fractions import Fraction
import math
import os
from pathlib import Path
import re
import shlex
import subprocess
from statistics import fmean
import sys
import time

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import r11_common  # noqa: E402,F401
from r11_common import (  # noqa: E402
    PROMPTS,
    R9_A_CKPT,
    R10_C_CKPT,
    RUNS,
    Progress,
    R11_ANY_CUE_RE,
    SUNG,
    bpm_1x_matches,
    bpm_matches,
    has_consec_interlude,
    has_midsong_intro,
    interlude_count,
    last_bar_has_vocal,
    max_consec_repeat_blocks,
    meter_matches,
    missing_sung_sections,
    note_syl_ratio,
    outro_stats,
    product_metrics,
    read,
    save,
    sec_after_outro,
    utc,
    vocal_notes_in_line,
    with_independent_seeds,
)
from r11_guard import GuardV9, _SECTION_LINE_V9  # noqa: E402

FLEX_ARMS = [
    ("Base-Guard-v9Flex-Bo4-T4", "base_v9flex_bo4", 0),
    ("R9-A-v9Flex-CBo2-T4", "r9a_v9flex", 1),
    ("R10-C-v9Flex-CBo2-T4", "r10c_v9flex", 2),
]


def flex_tol_s(target_s: float) -> float:
    """Return allowed duration tolerance: min(10s, 5% of target_s)."""
    return min(10.0, 0.05 * float(target_s))


class GuardV9Flex(GuardV9):
    """Guard-v9 with exact seconds-based +-5% (cap 10s) soft landing & lyric-first outro delay."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.tol_s = flex_tol_s(self.target_s)
        self.elastic_s = min(4.0, 0.03 * self.target_s)
        self.flex_q = 8

    def _header_or_music_line(self, line: str) -> bool:
        paired = super()._header_or_music_line(line)
        if paired and len(self.header) == 8 and self.ins == 0 and self.tempo:
            self.tol_s = flex_tol_s(self.target_s)
            self.elastic_s = min(4.0, 0.03 * self.target_s)
            self.flex_q = max(4, round(self.tol_s * self.tempo / 60.0))
            self.soft_margin_q = max(4, round((self.tol_s + self.elastic_s) * self.tempo / 60.0))
            self.earliest_end_q = max(
                self.soft_margin_q + 4,
                round((self.tol_s + self.elastic_s + 2.0) * self.tempo / 60.0),
            )
            self.W_close = max(float(self.earliest_end_q), min(48.0, float(self.Q_total) / 4.0))
        return paired

    def _consume(self, line: str) -> str:
        from r5_guard import _count_bar_rests

        if (
            len(self.header) >= 8
            and self.voice == "Vocal"
            and line
            and not line.startswith(("L:", "Q:", "M:", "K:", "%"))
        ):
            added, self._vocal_note_tied = vocal_notes_in_line(line, self._vocal_note_tied)
            self.emitted_vocal_notes += added

        if len(self.header) >= 8 and line.startswith("%"):
            m = _SECTION_LINE_V9.match(line)
            if m:
                sec = m.group(1).lower().replace("prechorus", "pre-chorus")
                self.current_section = sec
                self.seen_section = True
                self.section_bars = 0
                self.consec_sung_rest = 0
                if sec in ("interlude", "instrumental"):
                    self.interlude_count += 1
                elif sec in SUNG:
                    self._advance_sung_cursor(sec)

        if len(self.header) >= 8 and line.startswith(("L:", "Q:")):
            self.ready = False
            if line.startswith("L:"):
                self.unit = Fraction(line[2:])
            else:
                match = re.fullmatch(r"Q:1/4=([1-9]\d*)", line)
                if not match:
                    raise ValueError("invalid quarter tempo")
                tempo = int(match.group(1))
                self.Q_total = self.elapsed_q + self.R * Fraction(tempo, self.tempo)
                self.tempo = tempo
                self.flex_q = max(4, round(self.tol_s * self.tempo / 60.0))
                self.soft_margin_q = max(4, round((self.tol_s + self.elastic_s) * self.tempo / 60.0))
                self.earliest_end_q = max(
                    self.soft_margin_q + 4,
                    round((self.tol_s + self.elastic_s + 2.0) * self.tempo / 60.0),
                )
            return ""

        prev_ins = self.ins
        is_vocal_music = (
            len(self.header) >= 8
            and self.voice == "Vocal"
            and bool(line)
            and not line.startswith(("L:", "Q:", "M:", "K:", "%"))
        )
        paired = self._header_or_music_line(line)

        # Header M: meter lock immediately after T:.
        if (
            not paired
            and len(self.header) == 2
            and self.target_meter
            and not self._injected_meter
            and not self.partial
            and not self.error
            and self.mode != "r11_clock_only"
        ):
            meter_line = f"M:{self.target_meter}"
            self._header_or_music_line(meter_line)
            if not self.error and len(self.header) == 3:
                self._injected_meter = True
                self.meter_locked = True
                return meter_line + "\n"

        if not paired or self.error:
            if is_vocal_music and self.current_section in SUNG and not self.error:
                self.consec_sung_rest = _count_bar_rests(line, self.consec_sung_rest)
            return ""

        if self.ins > 0:
            self.open_tie = not self.ready
        bars = self.ins - prev_ins
        if bars > 0:
            self.section_bars += bars

        if not self.duration_control or not self.ready or bars <= 0:
            return ""

        n, d = self.meters["Ins"]
        block_q = Fraction(4 * n * 4, d)

        # 1. Lyric-first flexible outro entry.
        if not self.seen_outro:
            close_trigger_q = max(block_q + 4, Fraction(self.flex_q))
            if self.lyrics_mostly_done() and self.R <= close_trigger_q:
                return self._commit_outro("injected")
            if not self.lyrics_mostly_done():
                # Use up to +0.5 * tol_s overrun budget before injecting % outro.
                if self.remaining_s <= -0.5 * self.tol_s:
                    return self._commit_outro("injected")
                if self.R <= close_trigger_q:
                    self.outro_delays += 1
            # Repeat-block circuit breaker stays active once lyrics are done.
            if (
                self.consec_repeat_blocks >= 2
                and self.lyrics_mostly_done()
                and self.R <= max(36, 2.5 * self.soft_margin_q)
            ):
                self.repeat_outro_triggers += 1
                return self._commit_outro("injected")

        # 2. Intro cap redirect.
        intro_cap = self._intro_cap()
        if (
            intro_cap is not None
            and self.current_section == "intro"
            and self.section_bars >= intro_cap
            and self.R > self.W_close
            and not self.seen_outro
        ):
            self.intro_redirects += 1
            nxt = self._next_sung_section() or "verse"
            return self._emit_section(nxt)

        # 3. Sung-rest redirect (>=3 consecutive rest bars inside a sung section).
        if (
            self.current_section in SUNG
            and self.consec_sung_rest >= 3
            and not self.seen_outro
            and self.interlude_redirects < self._max_redirects()
        ):
            if self.R > self.W_close:
                self.interlude_redirects += 1
                if self._interlude_allowed():
                    return self._emit_section("interlude")
                nxt = self._next_sung_section()
                if nxt is None:
                    if self.R <= max(32, 2 * self.soft_margin_q):
                        return self._commit_outro("injected")
                    return self._emit_section("chorus")
                return self._emit_section(nxt)
            return self._commit_outro("injected")

        # 4. Long-interlude exit redirect (monotonic next unvisited section).
        if (
            self.current_section in ("interlude", "instrumental")
            and self.section_bars >= self._interlude_cap()
            and self.R > self.W_close
            and not self.seen_outro
            and self.interlude_exits < self._max_exits()
        ):
            self.interlude_exits += 1
            nxt = self._next_sung_section()
            if nxt is None:
                if self.R <= max(32, 2 * self.soft_margin_q):
                    return self._commit_outro("injected")
                return self._emit_section("chorus")
            return self._emit_section(nxt)

        return ""

    def report(self) -> dict:
        out = super().report()
        out["tol_s"] = self.tol_s
        out["flex_q"] = self.flex_q
        out["elastic_s"] = self.elastic_s
        return out


def polish_bpm_flex(row: dict, target_s: float) -> bool:
    """Deadband BPM polish: zero warp inside +-max(0.75, 0.65*tol_s); minimal shift otherwise."""
    import duration_planner as dp

    tol_s = flex_tol_s(target_s)
    inner_s = max(0.75, 0.65 * tol_s)
    seconds = float(row["T_abc"])
    if abs(seconds - float(target_s)) <= inner_s:
        return False
    goal_s = float(target_s) + inner_s if seconds > float(target_s) else float(target_s) - inner_s
    original = int(row["bpm"])
    choices = range(math.ceil(95 * original / 100), 105 * original // 100 + 1)
    bpm = min(choices, key=lambda b: (abs(seconds * original / b - goal_s), abs(b - original)))
    if bpm != original:
        text = re.sub(r"^Q:1/4=\d+", f"Q:1/4={bpm}", row["stripped_abc"], count=1, flags=re.M)
        score = dp.parse_abc(text)
        row.update(
            pre_polish_bpm=original,
            pre_polish_s=seconds,
            stripped_abc=text,
            bpm=score.bpm,
            T_abc=float(score.voices["Ins"].time * 60 / score.bpm),
        )
    return bpm != original


def aesthetic_bo_score_flex(prompt: dict, row: dict) -> float:
    """Structure-first Bo selector with +-0.85*tol_s deadband and +-tol_s tier gate."""
    if not row.get("abc_valid") or row.get("truncated") or row.get("T_abc") is None:
        return 2e6
    abc = row.get("stripped_abc") or ""
    style = prompt.get("style") or ""
    lyrics = prompt.get("lyrics") or ""
    tgt = float(prompt["target_s"])
    tol_s = flex_tol_s(tgt)
    err_s = abs(float(row["T_abc"]) - tgt)
    tier = 0 if err_s <= tol_s else 1

    mrep = float(row.get("motif_repetition") or 0.0)
    sung = float(row.get("vocal_sung_pct") or 0.0)
    rest = int(row.get("max_consec_sung_rest") or 0)
    ratio = row.get("note_syl_ratio")
    if ratio is None:
        ratio = note_syl_ratio(lyrics, abc)
    ratio = float(ratio)
    nll = row.get("mean_base_nll")
    nll_v = float(nll) if (nll is not None and math.isfinite(nll)) else 0.3

    if bpm_1x_matches(style, abc):
        bpm_pen = 0.0
    elif bpm_matches(style, abc):
        bpm_pen = 2.5
    else:
        bpm_pen = 7.0

    os_info = outro_stats(abc)
    ic = interlude_count(abc)
    rep_blocks = max_consec_repeat_blocks(abc)
    end_pen = 0.0 if row.get("end_reason") == "sampled_abc_end" else 14.0
    outro_pen = 0.0 if os_info["has_outro"] else 12.0
    if os_info["has_outro"] and row.get("outro_source") == "injected":
        outro_pen += 3.0
    if os_info["outro_vocal_bars"] >= 3:
        outro_pen += 10.0

    score = (
        0.05 * err_s
        + 2.5 * max(0.0, err_s - 0.85 * tol_s)
        + 1.2 * nll_v
        + max(0.0, 0.88 - ratio) * 28.0
        + max(0.0, ratio - 1.85) * 5.0
        + max(0.0, mrep - 0.48) * 18.0
        + max(0.0, 0.54 - sung) * 18.0
        + max(0, rest - 3) * 3.0
        + (0.0 if meter_matches(style, abc) else 10.0)
        + bpm_pen
        + (60.0 if os_info["sec_after_outro"] else 0.0)
        + (18.0 if last_bar_has_vocal(abc) else 0.0)
        + end_pen
        + outro_pen
        + (12.0 if (ic >= 3 or rep_blocks >= 2) else 0.0)
        + 4.0 * max(0, r11_common.excess_sung_sections(lyrics, abc))
        + (10.0 if has_midsong_intro(abc) else 0.0)
        + (8.0 if has_consec_interlude(abc) else 0.0)
        + (8.0 if missing_sung_sections(lyrics, abc) else 0.0)
    )
    return float(tier * 1000.0 + score)


def t4_frame_limits_flex(t_abc_s: float, target_s: float | None = None) -> tuple[int, int]:
    """Product-contract anchored T4 frame window for +-5% (cap 10s) flex mode."""
    t = float(t_abc_s)
    lo = t - min(6.0, 0.05 * t)
    hi = t + min(8.0, 0.06 * t)
    if target_s is not None:
        tgt = float(target_s)
        tol = flex_tol_s(tgt)
        lo = max(lo, min(t - 2.0, tgt - tol))
        hi = min(hi, max(t + 2.5, tgt + tol))
    if hi <= lo:
        hi = lo + 0.5
    return math.ceil((48000 * lo + 64) / 1920), math.floor((48000 * hi + 64) / 1920)


def product_metrics_flex(selected: list[dict], renders: list[dict], cov: list[dict] | None = None) -> dict:
    """Compute product KPIs with dur_ok defined as |T_audio - target_s| <= min(10s, 5%*target_s)."""
    r_by_id = {r["id"]: r for r in (renders or []) if r.get("rendered")}
    c_by_id = {r["id"]: r for r in (cov or []) if isinstance(r, dict) and "id" in r}
    dur_ok_n = nat_ok = lyr_ok = rep_ok = eff_ok = n_rend = 0
    for s in selected:
        sid = s["id"]
        if sid not in r_by_id:
            continue
        n_rend += 1
        r = r_by_id[sid]
        c = c_by_id.get(sid, {})
        abc = s.get("stripped_abc") or ""
        t_aud = r.get("T_audio") if r.get("T_audio") is not None else r.get("audio_s")
        tgt = float(s["target_s"])
        dur_ok = (t_aud is not None) and (abs(float(t_aud) - tgt) <= flex_tol_s(tgt))
        t4_end = r.get("t4_end_reason") or r.get("end_reason")
        is_nat = (
            bool(s.get("abc_valid"))
            and s.get("end_reason") == "sampled_abc_end"
            and not sec_after_outro(abc)
            and not last_bar_has_vocal(abc)
            and t4_end == "sampled_music_end"
        )
        recall = c.get("lyric_recall")
        last_hit = c.get("last_line_hit")
        is_lyr = (
            (s.get("note_syl_ratio") or 0.0) >= 0.85
            and (recall is None or float(recall) >= 0.78)
            and (last_hit is None or int(last_hit) == 1)
            and not s.get("missing_sung_sections")
        )
        is_rep = (
            float(s.get("motif_repetition") or 0.0) <= 0.55
            and interlude_count(abc) <= 2
            and max_consec_repeat_blocks(abc) < 2
            and not sec_after_outro(abc)
        )
        dur_ok_n += int(dur_ok)
        nat_ok += int(is_nat)
        lyr_ok += int(is_lyr)
        rep_ok += int(is_rep)
        eff_ok += int(dur_ok and is_nat and is_lyr and is_rep)
    denom = max(1, n_rend)
    return {
        "n_rendered": n_rend,
        "within_flex_tol_rate": dur_ok_n / denom,
        "natural_end_rate": nat_ok / denom,
        "lyric_complete_rate": lyr_ok / denom,
        "no_excess_repeat_rate": rep_ok / denom,
        "effective_pass_rate": eff_ok / denom,
    }


def symbolic_batch_flex(
    model,
    prompts: list[dict],
    mode: str,
    progress=None,
    use_section_guard: bool = True,
    fuse_projections: bool = True,
    track_nll: bool = True,
) -> list[dict]:
    from dataclasses import replace
    import torch
    from torch.nn import functional as F
    from yue2.batching import BatchGraphAR
    from yue2.cuda_graph import GraphAR
    import duration_planner as dp
    from r11_decode import FORCED_BUDGET, describe_r11
    from r4_decode import fast_sample_abc, make_abc_allowed_mask
    from r4_protocol import prompt_ids, tokenizer

    start = time.monotonic()
    tok = tokenizer()
    duration_prompt = mode == "prompt_guard_v9"
    prefixes = [prompt_ids(p, tok, duration_prompt) for p in prompts]
    unmasked = replace(dp.ABC, min_tokens=0)
    sampling = dp.ABC
    limit = sampling.max_tokens
    capacity = limit + FORCED_BUDGET
    n, _ = dp.admit(model, prefixes, capacity)
    if not 0 < n <= len(prompts):
        raise RuntimeError("invalid AR admission size")
    prompts, prefixes = prompts[:n], prefixes[:n]

    guards = [
        GuardV9Flex(
            p["target_s"],
            mode,
            p["lyrics"],
            style=p.get("style"),
            use_section_guard=use_section_guard,
            max_forced_tokens=FORCED_BUDGET - 32,
        )
        for p in prompts
    ]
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
    for i, p in enumerate(prompts):
        ids, g, forced, stop = sequences[i], guards[i], forced_tokens[i], stops[i]
        row = describe_r11(tok.decode(ids), stop is None, **g.report(), forced_tokens=forced, tokens=len(ids))
        polished = bool(row["abc_valid"] and polish_bpm_flex(row, p["target_s"]))
        row["bpm_polished"] = polished
        row["intervention"] = polished or g.outro_source == "injected" or stop == "aligned_abc_end"
        row["mean_base_nll"] = sums[i] / counts[i] if (track_nll and counts[i]) else None
        abc = row.get("stripped_abc") or ""
        os_info = outro_stats(abc) if row["abc_valid"] else {"has_outro": False, "outro_bars": 0, "outro_vocal_bars": 0, "sec_after_outro": False}
        row.update(
            sec_after_outro=os_info["sec_after_outro"],
            outro_bars=os_info["outro_bars"],
            outro_vocal_bars=os_info["outro_vocal_bars"],
            last_bar_has_vocal=last_bar_has_vocal(abc) if row["abc_valid"] else False,
            interlude_count=interlude_count(abc) if row["abc_valid"] else 0,
            max_consec_repeat_blocks=max_consec_repeat_blocks(abc) if row["abc_valid"] else 0,
        )
        row["aesthetic_bo_score_flex"] = aesthetic_bo_score_flex(p, row)
        result.append(row)
    return result


def t4_guarded_tokens_flex(model, assigned, prefixes, limit, progress, sampling):
    import torch
    from yue2.batching import BatchGraphAR
    from yue2.cuda_graph import GraphAR
    from yue2.protocol import CODEC_OFFSET, MUSIC_END
    from yue2.sampling import distribution

    n = len(assigned)
    windows = [t4_frame_limits_flex(p["T_abc"], target_s=p.get("target_s")) for p in assigned]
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


def t4_render_audio_flex(out, panel, generated):
    import soundfile as sf
    from yue2.pipeline import ARResult, SemanticResult
    from yue2.storage import identity
    import duration_planner as dp
    from r11_audio import apply_cosine_fadeout
    import r4_audio

    assigned = {p["id"]: p for p in panel if p["render_audio"] and not p["is_pair"]}
    by_id = {r["id"]: r for r in generated}
    jobs = sorted([(p, by_id[i]) for i, p in assigned.items()], key=lambda x: x[1].get("T_abc", float("inf")))
    progress = Progress("t4_audio_flex", len(jobs), "renders", path=out / "progress.json")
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
            limit = 1 + max(t4_frame_limits_flex(row["T_abc"], target_s=row.get("target_s"))[1] for row, _ in batch)
            n, _ = dp.admit(model, prefixes, limit)
            batch = batch[:n]
            progress.update(len(normal), operation="semantic_T4_render_flex", batch_size=n)
            started = time.perf_counter()
            outs = t4_guarded_tokens_flex(model, [r for r, _ in batch], prefixes[:n], limit, progress, sampling)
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


def run_flex_arm(mode_key: str, out_root: Path, r9a_ckpt: Path, r10c_ckpt: Path):
    from peft import PeftModel
    from r11_eval_arm import enrich_row_v11, needs_bo2_retry, symbolic_summary_v11
    from r6_eval_run import coverage_report
    import r5_eval_run as ev

    panel = with_independent_seeds(read(PROMPTS))
    main_prompts = [p for p in panel if not p["is_pair"]]
    assert len(main_prompts) == 24

    if mode_key == "base_v9flex_bo4":
        arm, dec_mode, n_draws, ckpt, do_bo2 = "Base-Guard-v9Flex-Bo4-T4", "base_guard_v9", 4, None, False
    elif mode_key == "r9a_v9flex":
        arm, dec_mode, n_draws, ckpt, do_bo2 = "R9-A-v9Flex-CBo2-T4", "prompt_guard_v9", 1, r9a_ckpt, True
    else:
        arm, dec_mode, n_draws, ckpt, do_bo2 = "R10-C-v9Flex-CBo2-T4", "prompt_guard_v9", 1, r10c_ckpt, True

    out = out_root / arm
    out.mkdir(parents=True, exist_ok=True)
    if ckpt is None:
        model = ev.dp.base_model().requires_grad_(False)
    else:
        model = ev.dp.merge(PeftModel.from_pretrained(ev.dp.base_model(), str(ckpt), local_files_only=True).eval())

    progress = Progress("stage1_flex", len(main_prompts) * n_draws, "draws", path=out / "progress.json")
    draws_by_id = {p["id"]: [] for p in main_prompts}
    jobs = [(p, k, dict(p, seed=p["seed"] + 1000 * k)) for p in main_prompts for k in range(n_draws)]
    pos = 0
    while pos < len(jobs):
        chunk = jobs[pos:pos + 12]
        outs = symbolic_batch_flex(model, [x[2] for x in chunk], dec_mode, progress, True, True, track_nll=(n_draws > 1 or do_bo2))
        for (p, k, _), r in zip(chunk, outs):
            row = enrich_row_v11(p, r, arm, k)
            row["aesthetic_bo_score_flex"] = aesthetic_bo_score_flex(p, row)
            draws_by_id[p["id"]].append(row)
        pos += len(outs)
        progress.update(pos)

    bo2_retries = 0
    if do_bo2:
        retry_ps = [p for p in main_prompts if needs_bo2_retry(draws_by_id[p["id"]][0])]
        bo2_retries = len(retry_ps)
        if retry_ps:
            rjobs = [dict(p, seed=p["seed"] + 1000) for p in retry_ps]
            pos = 0
            while pos < len(rjobs):
                chunk = rjobs[pos:pos + 12]
                orig = retry_ps[pos:pos + len(chunk)]
                outs = symbolic_batch_flex(model, chunk, dec_mode, progress, True, True, track_nll=True)
                for p, r in zip(orig, outs):
                    row = enrich_row_v11(p, r, arm, 1)
                    row["aesthetic_bo_score_flex"] = aesthetic_bo_score_flex(p, row)
                    draws_by_id[p["id"]].append(row)
                pos += len(outs)
    del model
    ev.release_cuda()
    save(out / "all_draws.json", draws_by_id)
    selected = [min(draws_by_id[p["id"]], key=lambda r: r["aesthetic_bo_score_flex"]) for p in main_prompts]
    save(out / f"{arm}.json", selected)

    renders = t4_render_audio_flex(out, panel, selected)
    ev.release_cuda()
    raw, clean = ev.transcribe(out, panel, renders)
    save(out / "lyric_clean_flat.json", clean)
    cov, grp = coverage_report(panel, selected, raw, clean)
    flacs = sum(r["rendered"] for r in renders)
    prod = product_metrics(selected, renders, cov)
    prod_flex = product_metrics_flex(selected, renders, cov)
    sym_m = symbolic_summary_v11(selected)
    sym_flex_ok = sum(
        bool(r.get("abc_valid")) and abs(float(r["T_abc"]) - float(r["target_s"])) <= flex_tol_s(r["target_s"])
        for r in selected
    )
    sym_m["within_flex_tol_rate"] = sym_flex_ok / max(1, len(selected))

    res = dict(
        status="ok" if flacs == 12 else "partial",
        utc=utc(),
        arm=arm,
        flacs=flacs,
        symbolic={arm: sym_m},
        audio={arm: ev.summary(renders, "audio")},
        T4={arm: ev.summary(renders, "t4")},
        product=prod,
        product_flex=prod_flex,
        lyric_clean=ev.lyric_means(clean),
        coverage=cov,
        coverage_summary=grp,
        guard="v9_flex",
        flex_rule="min(10s, 5%*target_s)",
        bo2_retries=bo2_retries,
        mean_draws=(24 + bo2_retries) / 24.0 if do_bo2 else float(n_draws),
    )
    save(out / "summary.json", res)
    print(
        utc(), "R11_FLEX_DONE", arm, res["status"], "flacs=", flacs,
        "sampled_end=", sym_m["sampled_end_count"],
        "eff_std=", f"{prod['effective_pass_rate']:.2%}",
        "eff_flex=", f"{prod_flex['effective_pass_rate']:.2%}",
        "nat=", f"{prod['natural_end_rate']:.2%}",
        "lyr=", f"{prod['lyric_complete_rate']:.2%}",
        "rep=", f"{prod['no_excess_repeat_rate']:.2%}",
        "aud=", res["audio"][arm],
        flush=True,
    )
    return res


def run_all_parallel(out_root: Path, r9a_ckpt: Path, r10c_ckpt: Path):
    from r11_pipeline import worker_env
    from r5_data_pipeline import stop_workers

    started = time.monotonic()
    status_path = out_root.parent / "flex_status.json"
    children = {}
    states = {}
    for name, mode, gpu in FLEX_ARMS:
        if (out_root / name / "summary.json").exists():
            res = read(out_root / name / "summary.json")
            states[name] = dict(gpu=gpu, status=res["status"], flacs=res["flacs"], reused=True)
            continue
        cmd = [
            sys.executable, str(Path(__file__).resolve()),
            "--mode", mode,
            "--out-root", str(out_root),
            "--r9a-ckpt", str(r9a_ckpt),
            "--r10c-ckpt", str(r10c_ckpt),
        ]
        log_path = out_root.parent / "logs" / f"{name}.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a") as log:
            print(utc(), shlex.join(cmd), file=log, flush=True)
            children[name] = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=worker_env(gpu), start_new_session=True)
        states[name] = dict(gpu=gpu, status="running", pid=children[name].pid, started=utc())
        time.sleep(5)
    try:
        while children:
            for name, child in list(children.items()):
                code = child.poll()
                if code is not None:
                    del children[name]
                    if code == 0 and (out_root / name / "summary.json").exists():
                        res = read(out_root / name / "summary.json")
                        states[name].update(status=res["status"], flacs=res["flacs"], product=res.get("product"), product_flex=res.get("product_flex"), finished=utc())
                    else:
                        states[name].update(status="failed", exit_code=code, finished=utc())
            st = "running" if children else ("ok" if all(s["status"] == "ok" for s in states.values()) else "partial")
            save(status_path, dict(status=st, utc=utc(), elapsed_s=time.monotonic() - started, workers=states))
            if children:
                time.sleep(15)
    except BaseException:
        stop_workers(children)
        raise
    if any(s["status"] == "failed" for s in states.values()):
        raise RuntimeError(f"flex run failed: {states}")
    return 0


def _feed_header(g: GuardV9Flex, bpm: int = 120):
    lines = ["X:1\n", "T:\n"]
    if not g.target_meter:
        lines.append("M:4/4\n")
    lines.extend([
        "L:1/4\n",
        f"Q:1/4={bpm}\n",
        'V: Vocal clef=treble name="Vocal Melody" snm="Vocal"\n',
        'V: Ins clef=treble name="Ins Melody" snm="Inst."\n',
        "K:C\n",
    ])
    for line in lines:
        g.feed(line)


def _feed_pair(g: GuardV9Flex, vline: str, iline: str) -> str:
    g.feed("V: Vocal\n")
    g.feed(vline + "\n")
    g.feed("V: Ins\n")
    return g.feed(iline + "\n")


def self_test():
    # 1. Exact flex tolerance rule.
    assert flex_tol_s(45) == 2.25
    assert flex_tol_s(75) == 3.75
    assert flex_tol_s(105) == 5.25
    assert flex_tol_s(150) == 7.50
    assert flex_tol_s(210) == 10.0
    assert flex_tol_s(270) == 10.0

    # 2. High-BPM seconds-based beat budgets (no 24q/36q cap choking 180 BPM long song).
    lyrics_long = "[Verse]\n" + "一二三四五六七八九十" * 10
    g_hi = GuardV9Flex(270, mode="base_guard_v9", lyrics=lyrics_long, style="Mandarin, Country, 180 BPM, 4/4")
    _feed_header(g_hi, bpm=180)
    assert g_hi.tol_s == 10.0
    assert g_hi.flex_q == 30
    assert g_hi.soft_margin_q == 42  # (10 + 4) * 180 / 60
    assert g_hi.earliest_end_q == 48  # (10 + 4 + 2) * 180 / 60
    assert g_hi.W_close >= 48.0

    # 3. Lyric-first outro delay: at 105s (tol=5.25s, half=2.625s -> -5.25q @ 120bpm),
    # MUST NOT inject % outro at R=6q, R=0q, or R=-2q when lyrics incomplete;
    # MUST inject once remaining_s <= -0.5*tol_s!
    g_d = GuardV9Flex(105, mode="base_guard_v9", lyrics="[Verse]\n" + "一二三四五六七八九十" * 4, style="Mandarin, Pop, 120 BPM, 4/4")
    _feed_header(g_d, bpm=120)
    assert g_d.Q_total == 210
    g_d.feed("% verse\n")
    # 12 * 16q = 192q (R=18q). Add 3 bars (12q) -> 204q (R=6q, rem=+3.0s): delay, NOT outro.
    for i in range(12):
        _feed_pair(g_d, "C4|Z3|" if i == 0 else "Z4|", "C4|Z3|")
    out = _feed_pair(g_d, "Z3|", "Z3|")
    assert out == "" and not g_d.seen_outro and g_d.outro_delays >= 1
    # +1 bar (4q) -> 208q (R=2q, rem=+1.0s): still delayed.
    assert _feed_pair(g_d, "Z|", "Z|") == "" and not g_d.seen_outro
    # +1 bar (4q) -> 212q (R=-2q, rem=-1.0s > -2.625s): still delayed!
    assert _feed_pair(g_d, "Z|", "Z|") == "" and not g_d.seen_outro
    # +1 bar (4q) -> 216q (R=-6q, rem=-3.0s <= -2.625s): NOW injects % outro!
    out = _feed_pair(g_d, "Z|", "Z|")
    assert out == "% outro\n" and g_d.seen_outro and g_d.outro_source == "injected"

    # 4. Deadband BPM polish: no change inside inner deadband, minimal shift outside.
    abc = (
        "X:1\nT:\nM:4/4\nL:1/4\nQ:1/4=120\n"
        'V: Vocal clef=treble name="Vocal Melody" snm="Vocal"\n'
        'V: Ins clef=treble name="Ins Melody" snm="Inst."\n'
        "K:C\n% verse\nV: Vocal\nC4|D4|\nV: Ins\nC4|D4|\n% outro\nV: Vocal\nC4|Z|\nV: Ins\nC4|Z|\n"
    )
    # 8.0s vs target 10.0s -> wait, tol=0.5, inner=0.75. Use target 8.5s (err=0.5s <= 0.75s -> no warp!)
    row_in = {"stripped_abc": abc, "bpm": 120, "T_abc": 8.0}
    assert polish_bpm_flex(row_in, 8.5) is False and row_in["bpm"] == 120
    row_out = {"stripped_abc": abc, "bpm": 120, "T_abc": 8.0}
    assert polish_bpm_flex(row_out, 9.0) is True and row_out["bpm"] < 120

    # 5. Deadband aesthetic_bo_score_flex: inside +-0.85*tol_s, cleaner ending beats closer-to-exact duration.
    prompt = {"target_s": 210, "style": "Mandarin, Pop, 92 BPM, 4/4", "lyrics": "[Verse]\n" + "一二三四五六七八九十\n" * 9}
    clean_abc = "M:4/4\nQ:1/4=92\n% verse\nV: Vocal\nC4|\n% outro\nV: Vocal\nZ|\n"
    base_row = {
        "abc_valid": True, "truncated": False, "T_abc": 210.0, "seen_outro": True,
        "stripped_abc": clean_abc, "motif_repetition": 0.35, "vocal_sung_pct": 0.80,
        "max_consec_sung_rest": 1, "note_syl_ratio": 1.0, "mean_base_nll": 0.30,
        "end_reason": "sampled_abc_end", "outro_source": "natural",
    }
    nat_offset = dict(base_row, T_abc=218.0)  # +8s <= 0.85*10=8.5s deadband
    cut_exact = dict(base_row, T_abc=210.0, end_reason="aligned_abc_end", outro_source="injected")
    out_of_tol = dict(base_row, T_abc=222.0)  # +12s > 10s tol -> tier 1
    assert aesthetic_bo_score_flex(prompt, nat_offset) < 1000.0
    assert aesthetic_bo_score_flex(prompt, nat_offset) < aesthetic_bo_score_flex(prompt, cut_exact)
    assert aesthetic_bo_score_flex(prompt, out_of_tol) >= 1000.0

    # 6. T4 flex window allows +10s on 210s when T_abc=218s.
    lo, hi = t4_frame_limits_flex(218.0, target_s=210.0)
    hi_s = (1920 * hi - 64) / 48000
    assert hi_s >= 220.0
    assert lo < hi

    # 7. product_metrics_flex honors min(10s, 5%*target_s).
    sel = [{"id": "s1", "target_s": 210, "abc_valid": True, "end_reason": "sampled_abc_end", "stripped_abc": clean_abc, "note_syl_ratio": 1.0, "motif_repetition": 0.3, "missing_sung_sections": False}]
    ren = [{"id": "s1", "rendered": True, "T_audio": 219.5, "t4_end_reason": "sampled_music_end"}]
    pf = product_metrics_flex(sel, ren, [])
    assert pf["within_flex_tol_rate"] == 1.0 and pf["effective_pass_rate"] == 1.0
    print("R11_FLEX_SELF_TEST_OK")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--mode", choices=("base_v9flex_bo4", "r9a_v9flex", "r10c_v9flex", "all"), default="all")
    p.add_argument("--out-root", type=Path, default=RUNS)
    p.add_argument("--r9a-ckpt", type=Path, default=R9_A_CKPT)
    p.add_argument("--r10c-ckpt", type=Path, default=R10_C_CKPT)
    args = p.parse_args()
    if args.self_test:
        self_test()
        return 0
    if args.mode == "all":
        return run_all_parallel(args.out_root, args.r9a_ckpt, args.r10c_ckpt)
    run_flex_arm(args.mode, args.out_root, args.r9a_ckpt, args.r10c_ckpt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
