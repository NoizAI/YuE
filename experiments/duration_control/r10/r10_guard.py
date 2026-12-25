"""R10 Guard-v8: prompt-faithful meter lock + lyric-aware outro delay + mid-song K: ban."""
from fractions import Fraction
from functools import lru_cache

import r10_common  # noqa: F401
from r10_common import LOCKABLE_METERS, est_syllables_multi, parse_prompt_meter, vocal_notes_in_line
from r2_guard import R2ClockGuard
from r4_guard import SUNG, outro, section_bans
from r4_protocol import tokenizer
from r5_guard import _partial_bars, r5_vocab
from r8_guard import R8Guard


@lru_cache(None)
def r10_vocab():
    tok = tokenizer()
    key_change = tuple(
        i for i in range(tok._enc.n_vocab)
        if tok.decode([i]).lstrip(" \t").startswith("K")
    )
    return {**r5_vocab(), "key_change": key_change}


class R10Guard(R8Guard):
    def __init__(self, target_s, mode="prompt_guard_v8", lyrics=None, style=None, use_section_guard=True):
        if mode not in ("nat_clean", "base_guard_v8", "prompt_guard_v8"):
            raise ValueError(mode)
        base_mode = {
            "nat_clean": "nat_clean",
            "base_guard_v8": "base_guard_v7",
            "prompt_guard_v8": "prompt_guard_v7",
        }[mode]
        super().__init__(target_s, base_mode, lyrics, use_section_guard)
        self.mode = mode
        req_meter = parse_prompt_meter(style)
        self.target_meter = req_meter if req_meter in LOCKABLE_METERS else None
        self._injected_meter = False
        self.meter_locked = False
        self.target_syllables = est_syllables_multi(lyrics or "")
        self.emitted_vocal_notes = 0
        self._vocal_note_tied = False
        self.outro_delays = 0
        self.key_change_bans = 0

    def lyrics_mostly_done(self):
        return self.target_syllables <= 0 or self.emitted_vocal_notes >= 0.88 * self.target_syllables

    def _ban_boundary_tie(self):
        if not self.duration_control or self.Q_total is None:
            return False
        if self.voice == "Vocal":
            thr = 8 if not self.lyrics_mostly_done() else 16
            return self.R <= thr
        if self.voice != "Ins" or self.vocal_tie:
            return False
        needed = self.vocal - self.ins
        if needed <= 0 or _partial_bars(self.partial) < needed - 1:
            return False
        n, d = self.meters["Ins"]
        next_R = self.R - Fraction(4 * n * needed, d)
        end_thr = 8 if not self.lyrics_mostly_done() else max(8, self.W_close / 2)
        if next_R <= end_thr:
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
        # Track pitched vocal noteheads incrementally before super()._consume updates state.
        if (
            len(self.header) >= 8
            and self.voice == "Vocal"
            and line
            and not line.startswith(("L:", "Q:", "M:", "K:", "%"))
        ):
            added, self._vocal_note_tied = vocal_notes_in_line(line, self._vocal_note_tied)
            self.emitted_vocal_notes += added

        prev_outro = self.outro_source
        prev_inj = self.injections

        out = super()._consume(line)

        # Upgrade 1: Lock header M: line immediately after T: when prompt specifies a standard meter.
        if (
            not out
            and len(self.header) == 2
            and self.target_meter
            and not self._injected_meter
            and not self.partial
            and not self.error
        ):
            meter_line = f"M:{self.target_meter}"
            R2ClockGuard._line(self, meter_line)
            if not self.error and len(self.header) == 3:
                self._injected_meter = True
                self.meter_locked = True
                return meter_line + "\n"

        # Upgrade 2: Delay premature % outro if vocal note count hasn't reached 88% of target syllables.
        if self.duration_control and not self.error and not self.lyrics_mostly_done():
            if out == "% outro\n" and self.R > 8:
                self.outro_source = prev_outro
                self.injections = prev_inj
                self.ready = True
                self.outro_delays += 1
                return ""
            if not out and self.ready and not self.seen_outro and 2 < self.R <= 8:
                self.ready = False
                self.outro_source = "injected"
                self.current_section = "outro"
                self.section_bars = 0
                self.consec_sung_rest = 0
                return self._emit("outro", outro(self.left))

        return out

    def bans(self):
        if self.error or self._in_tail or len(self.header) < 8:
            return ()
        if self.partial.startswith("%") and not self.partial[1:].strip():
            early = (
                (self.R > self.W_close) or (not self.lyrics_mostly_done() and self.R > 8)
                if self.duration_control
                else False
            )
            ids = set(section_bans(self.forbidden, early))
            if self.seen_section or self.ins > 0:
                ids.update(r5_vocab()["intro"])
            if self.current_section in ("interlude", "instrumental"):
                ids.update(r5_vocab()["interlude"])
            if self.duration_control:
                max_int = self._max_interludes()
                if (
                    self.R <= self.W_close
                    or (not self.lyrics_mostly_done() and self.R <= 24)
                    or (max_int is not None and self.interlude_count >= max_int)
                ):
                    ids.update(r5_vocab()["interlude"])
            return tuple(sorted(ids))
        # Upgrade 3: Always ban mid-song K: key changes (eliminates 'Voice key-change timelines differ').
        bans = set()
        if self.voice and self.partial == "":
            bans.update(r10_vocab()["key_change"])
            self.key_change_bans += 1
            if self.duration_control:
                bans.update(r5_vocab()["meter"])
        if self.duration_control and self._ban_boundary_tie():
            bans.update(r5_vocab()["tie"])
        return tuple(sorted(bans))

    def force_end(self):
        if not self.duration_control:
            return False
        end_thr = 2 if not self.lyrics_mostly_done() else 4
        return not self.error and self.ready and self.R <= end_thr

    def report(self):
        return {
            **super().report(),
            "meter_locked": self.meter_locked,
            "target_meter": self.target_meter,
            "emitted_vocal_notes": self.emitted_vocal_notes,
            "target_syllables": self.target_syllables,
            "outro_delays": self.outro_delays,
            "key_change_bans": self.key_change_bans,
        }
