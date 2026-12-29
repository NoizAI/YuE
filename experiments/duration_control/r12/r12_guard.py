"""Guard-v12 & Guard-v12-Flex: unambiguous `% [end=XXs]` closing cue + all Guard-v9 fixes."""
from __future__ import annotations

from fractions import Fraction
import re

import r12_common  # noqa: F401
from r12_common import (
    SUNG,
    format_closing_cue,
    format_closing_cue_r12,
    vocal_notes_in_line,
)
from r11_flex_eval import flex_tol_s
from r11_guard import GuardV9, _SECTION_LINE_V9, r11_vocab
from r4_guard import section_bans
from r5_guard import _count_bar_rests

VALID_R12_MODES = (
    "nat_clean",
    "base_guard_v9",
    "prompt_guard_v9",
    "r11_clock_only",
    "r11_guard_v9",
    "r12_clock_only",
    "r12_guard_v12",
)


class GuardV12(GuardV9):
    """GuardV9 extended with unambiguous `% [end=XXs]\\n` closing cue and passive_clock routing."""

    def __init__(
        self,
        target_s: float,
        mode: str = "r12_guard_v12",
        lyrics: str | None = None,
        style: str | None = None,
        use_section_guard: bool = True,
        max_forced_tokens: int = 480,
    ):
        if mode not in VALID_R12_MODES:
            raise ValueError(f"Unsupported GuardV12 mode: {mode!r}")
        base_mode = (
            "r11_clock_only" if mode == "r12_clock_only"
            else "r11_guard_v9" if mode == "r12_guard_v12"
            else mode
        )
        super().__init__(
            target_s=target_s,
            mode=base_mode,
            lyrics=lyrics,
            style=style,
            use_section_guard=use_section_guard,
            max_forced_tokens=max_forced_tokens,
        )
        self.mode = mode
        self.r12_closing_syntax = mode in ("r12_clock_only", "r12_guard_v12")
        self.passive_clock = mode in ("r11_clock_only", "r12_clock_only")
        self.clocked = mode in ("r11_clock_only", "r11_guard_v9", "r12_clock_only", "r12_guard_v12")
        self.duration_control = mode in ("base_guard_v9", "prompt_guard_v9", "r11_guard_v9", "r12_guard_v12")
        self.guarded = True

    def _closing_cue_if_due(self) -> str:
        """Emit standalone `% [end=XXs]\\n` (R12) or `% [left=XXs]\\n` (R11) when remaining_s <= 8s."""
        if not self.clocked or not self.ready or self.Q_total is None:
            return ""
        rs = self.remaining_s
        due = (rs <= 8.0) or (self.seen_outro and self.section_bars >= 2 and rs <= 12.0)
        if not due:
            return ""
        q_sec = max(0, int(round(rs))) if rs <= 20.0 else int(round(rs / 5.0) * 5)
        if self._last_closing_q == q_sec:
            return ""
        self._last_closing_q = q_sec
        self._closing_cue_sent = True
        self._after_closing_cue = True
        self.event = "closing"
        self.injections += 1
        return format_closing_cue_r12(rs) if self.r12_closing_syntax else format_closing_cue(rs)

    def _consume(self, line: str) -> str:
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
            return ""

        prev_ins = self.ins
        is_vocal_music = (
            len(self.header) >= 8
            and self.voice == "Vocal"
            and bool(line)
            and not line.startswith(("L:", "Q:", "M:", "K:", "%"))
        )
        paired = self._header_or_music_line(line)

        if (
            not paired
            and len(self.header) == 2
            and self.target_meter
            and not self._injected_meter
            and not self.partial
            and not self.error
            and not self.passive_clock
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

        if self.passive_clock:
            return self._closing_cue_if_due()

        if not self.duration_control or not self.ready or bars <= 0:
            return ""

        n, d = self.meters["Ins"]
        block_q = Fraction(4 * n * 4, d)

        if not self.seen_outro:
            close_trigger_q = max(block_q + 4, Fraction(self.soft_margin_q))
            if self.lyrics_mostly_done() and self.R <= close_trigger_q:
                return self._commit_outro("injected")
            if not self.lyrics_mostly_done():
                if self.R <= 8:
                    return self._commit_outro("injected")
                if self.R <= close_trigger_q:
                    self.outro_delays += 1
            if (
                (self.consec_repeat_blocks >= 2 and self.lyrics_mostly_done() and self.R <= max(36, 2.5 * self.soft_margin_q))
                or (self.consec_repeat_blocks >= 3 and self.R <= max(48, 3.0 * self.soft_margin_q))
            ):
                self.repeat_outro_triggers += 1
                return self._commit_outro("injected")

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

        return self._closing_cue_if_due()

    def bans(self) -> tuple[int, ...]:
        if self.error or len(self.header) < 8:
            return ()
        v = r11_vocab()
        ids: set[int] = set()

        if self.duration_control and self.seen_outro and self.voice is None and self.partial == "":
            ids.update(v["percent_all"])
        elif self.clocked and self.voice is None and self.partial == "":
            ids.update(v["percent_cross"])

        if self.voice and self.partial == "":
            if not self.passive_clock:
                ids.update(v["key_change"])
                self.key_change_bans += 1
            if self.duration_control and not self._in_tail:
                ids.update(v["meter"])

        if self.clocked and self._after_closing_cue and self.voice is None and self.partial == "":
            for k in ("verse", "chorus", "pre-chorus", "bridge", "intro", "interlude", "outro", "silence"):
                ids.update(v[k])

        if self._in_tail or self.passive_clock:
            return tuple(sorted(ids))

        if self.partial.startswith("%") and not self.partial[1:].strip():
            early = (
                (self.R > self.W_close) or (not self.lyrics_mostly_done() and self.R > 8)
                if self.duration_control
                else False
            )
            ids.update(section_bans(self.forbidden, early))
            if self.seen_outro:
                for k in ("verse", "chorus", "pre-chorus", "bridge", "intro", "interlude", "outro"):
                    ids.update(v[k])
            if self.seen_section or self.ins > 0:
                ids.update(v["intro"])
            if self.current_section in ("interlude", "instrumental"):
                ids.update(v["interlude"])
            if self.duration_control and not self._interlude_allowed():
                ids.update(v["interlude"])
            return tuple(sorted(ids))

        if self.duration_control and self._ban_boundary_tie():
            ids.update(v["tie"])
        return tuple(sorted(ids))


class GuardV12Flex(GuardV12):
    """Guard-v12 with +-5% (cap 10s) lyric-first outro delay, repb>=3 breaker, and closing cues."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.tol_s = flex_tol_s(self.target_s)
        self.elastic_s = min(4.0, 0.03 * self.target_s)
        self.flex_q = 8

    def _update_flex_budgets(self) -> None:
        self.tol_s = flex_tol_s(self.target_s)
        self.elastic_s = min(4.0, 0.03 * self.target_s)
        self.flex_q = max(4, round(self.tol_s * self.tempo / 60.0))
        self.soft_margin_q = max(4, round((self.tol_s + self.elastic_s) * self.tempo / 60.0))
        self.earliest_end_q = max(
            self.soft_margin_q + 4,
            round((self.tol_s + self.elastic_s + 2.0) * self.tempo / 60.0),
        )
        self.W_close = max(float(self.earliest_end_q), min(48.0, float(self.Q_total) / 4.0))

    def _header_or_music_line(self, line: str) -> bool:
        paired = super()._header_or_music_line(line)
        if paired and len(self.header) == 8 and self.ins == 0 and self.tempo:
            self._update_flex_budgets()
        return paired

    def _consume(self, line: str) -> str:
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
                self._update_flex_budgets()
            return ""

        prev_ins = self.ins
        is_vocal_music = (
            len(self.header) >= 8
            and self.voice == "Vocal"
            and bool(line)
            and not line.startswith(("L:", "Q:", "M:", "K:", "%"))
        )
        paired = self._header_or_music_line(line)

        if (
            not paired
            and len(self.header) == 2
            and self.target_meter
            and not self._injected_meter
            and not self.partial
            and not self.error
            and not self.passive_clock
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

        if self.passive_clock:
            return self._closing_cue_if_due()

        if not self.duration_control or not self.ready or bars <= 0:
            return ""

        n, d = self.meters["Ins"]
        block_q = Fraction(4 * n * 4, d)

        if not self.seen_outro:
            close_trigger_q = max(block_q + 4, Fraction(self.flex_q))
            if self.lyrics_mostly_done() and self.R <= close_trigger_q:
                return self._commit_outro("injected")
            if not self.lyrics_mostly_done():
                if self.remaining_s <= -0.5 * self.tol_s:
                    return self._commit_outro("injected")
                if self.R <= close_trigger_q:
                    self.outro_delays += 1
            if (
                (self.consec_repeat_blocks >= 2 and self.lyrics_mostly_done() and self.R <= max(36, 2.5 * self.soft_margin_q))
                or (self.consec_repeat_blocks >= 3 and self.R <= max(48, 3.0 * self.soft_margin_q))
            ):
                self.repeat_outro_triggers += 1
                return self._commit_outro("injected")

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

        return self._closing_cue_if_due()

    def report(self) -> dict:
        out = super().report()
        out["tol_s"] = self.tol_s
        out["flex_q"] = self.flex_q
        out["elastic_s"] = self.elastic_s
        return out
