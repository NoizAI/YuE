"""R8 Guard-v7: always ban mid-song % intro & consec interludes, dynamic interlude/redirect caps."""
from fractions import Fraction

import r8_common  # noqa: F401
from r4_guard import R4ClockGuard, SUNG, outro, section_bans
from r5_guard import R5ClockGuard, SECTION_LINE, _count_bar_rests, _partial_bars, r5_vocab


class R8Guard(R5ClockGuard):
    def __init__(self, target_s, mode="prompt_guard_v7", lyrics=None, use_section_guard=True):
        if mode not in ("nat_clean", "base_guard_v7", "prompt_guard_v7"):
            raise ValueError(mode)
        super().__init__(target_s, "base_guard_v5", lyrics, use_section_guard)
        self.mode = mode
        self.duration_control = mode != "nat_clean"
        self.anti_pad = self.duration_control
        self.clocked = False
        self.guarded = True
        self.interlude_count = 0

    def _interlude_cap(self):
        return 4 if self.target_s <= 90 else 8

    def _max_interludes(self):
        if "interlude" in self.lyric_headers:
            return None
        if self.target_s <= 55:
            return 1
        if self.target_s <= 90:
            return 2
        return None

    def _max_redirects(self):
        return 1 if self.target_s <= 90 else 2

    def _max_exits(self):
        return 1 if self.target_s <= 90 else 3

    def _emit_section(self, name):
        out = super()._emit_section(name)
        if name.lower() in ("interlude", "instrumental"):
            self.interlude_count += 1
        return out

    def _ban_boundary_tie(self):
        if not self.duration_control or self.Q_total is None:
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
        if next_R <= max(8, self.W_close / 2):
            return True
        cap = self._intro_cap()
        if cap is not None and self.current_section == "intro" and self.section_bars + needed >= cap and next_R > self.W_close:
            return True
        if (
            self.current_section in SUNG
            and self.consec_sung_rest >= 3
            and not self.seen_outro
            and self.interlude_redirects < self._max_redirects()
        ):
            return True
        if (
            self.current_section in ("interlude", "instrumental")
            and self.section_bars + needed >= self._interlude_cap()
            and next_R > self.W_close
            and self.interlude_exits < self._max_exits()
        ):
            return True
        return False

    def _consume(self, line):
        if line.startswith("%"):
            m = SECTION_LINE.match(line)
            if m:
                sec = m.group(1).lower().replace("prechorus", "pre-chorus")
                self.current_section = sec
                self.seen_section = True
                self.section_bars = 0
                self.consec_sung_rest = 0
                if sec in ("interlude", "instrumental"):
                    self.interlude_count += 1
        if not self.duration_control:
            # Never inject outro/budget/sections in nat_clean sampling.
            saved = self.guarded
            self.guarded = False
            try:
                R4ClockGuard._consume(self, line)
            finally:
                self.guarded = saved
            return ""
        prev_ins = self.ins
        is_vocal_music = (
            len(self.header) >= 8
            and self.voice == "Vocal"
            and line
            and not line.startswith(("L:", "Q:", "M:", "K:"))
        )
        prev_outro = self.outro_source
        prev_inj = self.injections
        out = R4ClockGuard._consume(self, line)
        if is_vocal_music and self.current_section in SUNG and not self.error:
            self.consec_sung_rest = _count_bar_rests(line, self.consec_sung_rest)
        if not self.error and out == "% outro\n" and self.R <= 4:
            self.outro_source = prev_outro
            self.injections = prev_inj
            self.ready = True
            out = ""
        if self.error:
            return out
        bars = self.ins - prev_ins
        if bars > 0:
            self.section_bars += bars
        if out or not self.ready or bars <= 0:
            return out
        if not self.seen_outro:
            n, d = self.meters["Ins"]
            block_q_est = Fraction(4 * n * 4, d)
            if 4 < self.R <= max(block_q_est, self.W_close / 2):
                self.ready = False
                self.outro_source = "injected"
                self.current_section = "outro"
                self.section_bars = 0
                self.consec_sung_rest = 0
                return self._emit("outro", outro(self.left))
        intro_cap = self._intro_cap()
        if (
            intro_cap is not None
            and self.current_section == "intro"
            and self.section_bars >= intro_cap
            and self.R > self.W_close
        ):
            self.intro_redirects += 1
            return self._emit_section(self.first_sung)
        if (
            self.current_section in SUNG
            and self.consec_sung_rest >= 3
            and not self.seen_outro
            and self.interlude_redirects < self._max_redirects()
        ):
            if self.R > self.W_close:
                self.interlude_redirects += 1
                max_int = self._max_interludes()
                allow_int = max_int is None or self.interlude_count < max_int
                target = "interlude" if allow_int else self.resume_sung
                return self._emit_section(target)
            if 4 < self.R <= self.W_close:
                self.ready = False
                self.outro_source = "injected"
                self.current_section = "outro"
                self.section_bars = 0
                self.consec_sung_rest = 0
                return self._emit("outro", outro(self.left))
        if (
            self.current_section in ("interlude", "instrumental")
            and self.section_bars >= self._interlude_cap()
            and self.R > self.W_close
            and self.interlude_exits < self._max_exits()
        ):
            self.interlude_exits += 1
            return self._emit_section(self.resume_sung)
        return ""

    def mask_end(self, step, limit):
        self._in_tail = step >= limit - 128
        if not self.duration_control:
            return False
        return not self.error and step < limit - 128 and (not self.ready or self.R > 8)

    def bans(self):
        if self.error or self._in_tail or len(self.header) < 8:
            return ()
        if self.partial.startswith("%") and not self.partial[1:].strip():
            early = (self.R > self.W_close) if self.duration_control else False
            ids = set(section_bans(self.forbidden, early))
            if self.seen_section or self.ins > 0:
                ids.update(r5_vocab()["intro"])
            if self.current_section in ("interlude", "instrumental"):
                ids.update(r5_vocab()["interlude"])
            if self.duration_control:
                max_int = self._max_interludes()
                if self.R <= self.W_close or (max_int is not None and self.interlude_count >= max_int):
                    ids.update(r5_vocab()["interlude"])
            return tuple(sorted(ids))
        if not self.duration_control:
            return ()
        bans = set()
        if self.voice and self.partial == "":
            bans.update(r5_vocab()["meter"])
        if self._ban_boundary_tie():
            bans.update(r5_vocab()["tie"])
        return tuple(sorted(bans))

    def sampled_end(self, step, limit):
        if self.error:
            self.end_reason = "error_release"
        elif self.duration_control and step >= limit - 128 and (not self.ready or self.R > 8):
            self.end_reason = "safety_valve"
        else:
            self.end_reason = "sampled_abc_end"

    def force_end(self):
        if not self.duration_control:
            return False
        return not self.error and self.ready and self.R <= 4

    def report(self):
        return {**super().report(), "interlude_count": self.interlude_count}
