"""R4 quarter-note clock with recoverable R5 guard masks and optional anti-padding rules."""
import re
from functools import lru_cache
from fractions import Fraction

import r5_common  # Register the shared duration-control imports.
import duration_planner as dp
from r4_guard import (R4ClockGuard, SUNG, section_names, section_bans, vocab as r4_vocab,
                      closing, budget, inline, outro)
from r4_protocol import tokenizer

SECTION_LINE = re.compile(r"^%(?:\s+\[left=\d+q\])?\s+([A-Za-z-]+)\b")
CHORD_QUOTES = re.compile(r'"[^"]*"')
PITCH = re.compile(r"[A-Ga-g]")


@lru_cache(None)
def r5_vocab():
    tok = tokenizer()
    meter = tuple(i for i in range(tok._enc.n_vocab)
                  if tok.decode([i]).lstrip(" \t").startswith("M"))
    intro_ids = {i for i in range(tok._enc.n_vocab)
                 if tok.decode([i]).lstrip(" ").casefold().startswith("intro")}
    for word in ("intro", "Intro", "INTRO"):
        for space in ("", " "):
            token = tok.encode(space + word)[0]
            piece = tok.decode([token]).lstrip(" ").casefold()
            if piece and not "interlude".startswith(piece) and not "instrumental".startswith(piece):
                intro_ids.add(token)
    interlude_ids = {
        i for i in range(tok._enc.n_vocab)
        if tok.decode([i]).lstrip(" ").casefold().startswith(("inter", "inst"))
    }
    for word in ("interlude", "Interlude", "INTERLUDE", "instrumental", "Instrumental", "INSTRUMENTAL"):
        for space in ("", " "):
            token = tok.encode(space + word)[0]
            piece = tok.decode([token]).lstrip(" ").casefold()
            if piece and not "intro".startswith(piece):
                interlude_ids.add(token)
    tie = tuple(i for i in range(tok._enc.n_vocab) if "-" in tok.decode([i]))
    return {**r4_vocab(), "meter": meter, "intro": tuple(sorted(intro_ids)),
            "interlude": tuple(sorted(interlude_ids)), "tie": tie}


def _partial_bars(partial):
    total = 0
    for raw in partial.split("|")[:-1]:
        bar = raw.strip()
        if not bar:
            continue
        m = re.fullmatch(r"Z(\d*)", bar)
        total += int(m.group(1) or 1) if m else 1
    return total


def _count_bar_rests(line, consec):
    for raw in line.rstrip("|").split("|"):
        bar = raw.strip()
        if not bar:
            continue
        m = re.fullmatch(r"Z([2-9]\d*)", bar)
        if m:
            consec += int(m.group(1))
        elif PITCH.search(CHORD_QUOTES.sub("", bar)):
            consec = 0
        else:
            consec += 1
    return consec


class R5ClockGuard(R4ClockGuard):
    def __init__(self, target_s, mode="clock_only", lyrics=None, use_section_guard=True):
        if mode not in ("clock_only", "r5_guard_v1", "r5_guard_v2", "base_guard_v4", "base_guard_v5"):
            raise ValueError(mode)
        super().__init__(target_s, "clock_only", lyrics, use_section_guard)
        self.mode = mode
        self.guarded = mode != "clock_only"
        self.clocked = mode in ("clock_only", "r5_guard_v1", "r5_guard_v2")
        self.anti_pad = mode in ("r5_guard_v2", "base_guard_v5")
        ordered = [s.lower().replace("prechorus", "pre-chorus")
                   for s in re.findall(r"\[\s*([a-zA-Z-]+)\s*\]", lyrics or "")]
        self.lyric_headers = set(ordered)
        self.first_sung = next((s for s in ordered if s in SUNG), "verse")
        self.resume_sung = next((s for s in ordered if s == "chorus"), self.first_sung)
        self.current_section = None
        self.seen_section = False
        self.section_bars = 0
        self.consec_sung_rest = 0
        self.intro_redirects = 0
        self.interlude_redirects = 0
        self.interlude_exits = 0
        self._in_tail = False

    def _emit_section(self, name):
        text = f"% [left={self.left}q] {name}\n" if self.clocked else f"% {name}\n"
        self.event = "section_redirect"
        self.injections += 1
        self.current_section = name.lower()
        self.seen_section = True
        self.section_bars = 0
        self.consec_sung_rest = 0
        self.ready = False
        return text

    def _intro_cap(self):
        if not self.anti_pad or "intro" in self.lyric_headers:
            return None
        if self.target_s <= 55:
            return 2
        if self.target_s <= 90:
            return 4
        return None

    def _ban_boundary_tie(self):
        if not self.anti_pad or self.Q_total is None:
            return False
        if self.voice == "Vocal":
            return self.R <= 16
        if self.voice != "Ins" or self.vocal_tie:
            return False
        needed = self.vocal - self.ins
        if needed <= 0 or _partial_bars(self.partial) < needed - 1:
            return False
        n, d = self.meters["Ins"]
        next_R = self.R - Fraction(4 * n * needed, d)
        # 1. Entering closing / outro / end window (prevents dangling ties blocking outro or force_end).
        if next_R <= max(8, self.W_close / 2):
            return True
        # 2. Intro cap due on this block.
        cap = self._intro_cap()
        if cap is not None and self.current_section == "intro" and self.section_bars + needed >= cap and next_R > self.W_close:
            return True
        # 3. Sung-rest redirect due on this block (Rule 2).
        if self.current_section in SUNG and self.consec_sung_rest >= 3 and not self.seen_outro:
            return True
        # 4. Long interlude exit due on this block (Rule 2b).
        if self.current_section == "interlude" and self.section_bars + needed >= 8 and next_R > self.W_close:
            return True
        return False

    def _consume(self, line):
        if self.anti_pad and line.startswith("%"):
            m = SECTION_LINE.match(line)
            if m:
                self.current_section = m.group(1).lower().replace("prechorus", "pre-chorus")
                self.seen_section = True
                self.section_bars = 0
                self.consec_sung_rest = 0
        prev_ins = self.ins
        is_vocal_music = (
            self.anti_pad
            and len(self.header) >= 8
            and self.voice == "Vocal"
            and line
            and not line.startswith(("L:", "Q:", "M:", "K:"))
        )
        prev_outro = self.outro_source
        prev_inj = self.injections
        out = super()._consume(line)
        if is_vocal_music and self.current_section in SUNG and not self.error:
            self.consec_sung_rest = _count_bar_rests(line, self.consec_sung_rest)
        if self.anti_pad and not self.clocked and not self.error and out == "% outro\n" and self.R <= 4:
            self.outro_source = prev_outro
            self.injections = prev_inj
            self.ready = True
            out = ""
        if not self.anti_pad or self.error:
            return out
        bars = self.ins - prev_ins
        if bars > 0:
            self.section_bars += bars
        if out or not self.ready or bars <= 0:
            return out
        # For unclocked Base, inject % outro when ~1 natural 4-bar block remains so outro lands near R=0.
        if not self.clocked and not self.seen_outro:
            n, d = self.meters["Ins"]
            block_q_est = Fraction(4 * n * 4, d)
            if 4 < self.R <= max(block_q_est, self.W_close / 2):
                self.ready = False
                self.outro_source = "injected"
                self.current_section = "outro"
                self.section_bars = 0
                self.consec_sung_rest = 0
                return self._emit("outro", outro(self.left))
        # Rule 1: Cap intro (1 block / 2-bar threshold for <=55s, 4-bar for 55-90s) when lyrics have no [Intro].
        intro_cap = self._intro_cap()
        if (
            intro_cap is not None
            and self.current_section == "intro"
            and self.section_bars >= intro_cap
            and self.R > self.W_close
        ):
            self.intro_redirects += 1
            return self._emit_section(self.first_sung)
        # Rule 2: Redirect >=3 consecutive rest-only bars in a sung section to % interlude (or % outro).
        if (
            self.current_section in SUNG
            and self.consec_sung_rest >= 3
            and not self.seen_outro
        ):
            if self.R > self.W_close:
                self.interlude_redirects += 1
                target = (
                    self.resume_sung
                    if (self.target_s <= 55 and "interlude" not in self.lyric_headers)
                    else "interlude"
                )
                return self._emit_section(target)
            if (4 if not self.clocked else 0) < self.R <= self.W_close:
                self.ready = False
                self.outro_source = "injected"
                self.current_section = "outro"
                self.section_bars = 0
                self.consec_sung_rest = 0
                return self._emit("outro", outro(self.left))
        # Rule 2b: Exit long >=8-bar interlude back to sung section if ample budget remains.
        if (
            self.current_section == "interlude"
            and self.section_bars >= 8
            and self.R > self.W_close
        ):
            self.interlude_exits += 1
            return self._emit_section(self.resume_sung)
        return ""

    def mask_end(self, step, limit):
        # R4.mask calls this before bans() on every draw, including the safety window.
        self._in_tail = step >= limit - 128
        return self.guarded and not self.error and step < limit - 128 and (not self.ready or self.R > 8)

    def bans(self):
        if not self.guarded or self.error or self._in_tail or len(self.header) < 8:
            return ()
        if self.partial.startswith("%") and not self.partial[1:].strip():
            ids = set(section_bans(self.forbidden, self.R > self.W_close))
            if self.anti_pad:
                if self.target_s <= 55 and "interlude" not in self.lyric_headers:
                    ids.update(r5_vocab()["interlude"])
                if self.seen_section or self.ins > 0:
                    ids.update(r5_vocab()["intro"])
            return tuple(sorted(ids))
        bans = set()
        if self.voice and self.partial == "":
            bans.update(r5_vocab()["meter"])
        if self._ban_boundary_tie():
            bans.update(r5_vocab()["tie"])
        return tuple(sorted(bans))

    def sampled_end(self, step, limit):
        if self.error:
            self.end_reason = "error_release"
        elif self.guarded and step >= limit - 128 and (not self.ready or self.R > 8):
            self.end_reason = "safety_valve"
        else:
            self.end_reason = "sampled_abc_end"

    def force_end(self):
        end_thr = 4 if (self.anti_pad and not self.clocked) else 0
        return self.guarded and not self.error and self.ready and self.R <= end_thr

    def report(self):
        base = super().report()
        return {
            **base,
            "intro_redirects": self.intro_redirects,
            "interlude_redirects": self.interlude_redirects,
            "interlude_exits": self.interlude_exits,
        }
