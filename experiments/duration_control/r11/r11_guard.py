"""Guard-v9: terminal outro lock, wide soft-landing, lyric-pressure budget, anti-ping-pong, and R11 seconds cues."""
from __future__ import annotations

from fractions import Fraction
from functools import lru_cache
import re

import r11_common  # noqa: F401
from r11_common import (
    LOCKABLE_METERS,
    SUNG,
    collapsed_lyric_sung_sections,
    est_syllables_multi,
    format_closing_cue,
    format_section_cue,
    parse_prompt_meter,
    vocal_notes_in_line,
)
import duration_planner as dp
from r4_guard import OUTRO, SILENCE, section_bans, section_names
from r4_protocol import tokenizer
from r5_guard import _count_bar_rests, _partial_bars, r5_vocab

_SECTION_LINE_V9 = re.compile(r"^%(?:\s+\[left=\d+[qs]\])?\s+([A-Za-z-]+)\b")
_OUTRO_LINE_V9 = re.compile(r"^%(?:\s+\[left=\d+[qs]\])?\s+outros?\b", re.I)

VALID_GUARD_MODES = (
    "nat_clean",
    "base_guard_v9",
    "prompt_guard_v9",
    "r11_clock_only",
    "r11_guard_v9",
)


@lru_cache(None)
def r11_vocab():
    tok = tokenizer()
    n_vocab = tok._enc.n_vocab
    key_change = []
    percent_all = []
    percent_cross = []
    for i in range(n_vocab):
        piece = tok.decode([i])
        if piece.lstrip(" \t").startswith("K"):
            key_change.append(i)
        if piece.startswith("%"):
            percent_all.append(i)
            if len(piece) > 1:
                percent_cross.append(i)
    return {
        **r5_vocab(),
        "key_change": tuple(key_change),
        "percent_all": tuple(percent_all),
        "percent_cross": tuple(percent_cross),
    }


class GuardV9:
    """Self-contained Guard-v9 fixing all 12-case audit defects and GPT P0/P1 risks.

    Modes:
      - `nat_clean`: header meter lock + mid-song K: ban only.
      - `base_guard_v9` / `prompt_guard_v9`: unclocked Guard-v9.
      - `r11_clock_only`: pure passive seconds-cue injection (ZERO masks/cuts/redirects).
      - `r11_guard_v9`: seconds-cue injection + Guard-v9 safety floor.
    """

    def __init__(
        self,
        target_s: float,
        mode: str = "prompt_guard_v9",
        lyrics: str | None = None,
        style: str | None = None,
        use_section_guard: bool = True,
        max_forced_tokens: int = 480,
    ):
        if mode not in VALID_GUARD_MODES:
            raise ValueError(f"Unsupported GuardV9 mode: {mode!r}")
        self.mode = mode
        self.target_s = float(target_s)
        self.clocked = mode in ("r11_clock_only", "r11_guard_v9")
        self.duration_control = mode in ("base_guard_v9", "prompt_guard_v9", "r11_guard_v9")
        self.guarded = True
        self.max_forced_tokens = int(max_forced_tokens)

        headers = section_names(lyrics or "")
        self.lyric_headers = set(headers)
        keep_chorus = {"chorus"} if (headers & SUNG) == {"verse"} else set()
        self.forbidden = (
            tuple(sorted((SUNG - headers) - keep_chorus))
            if (use_section_guard and headers and self.duration_control)
            else ()
        )
        self.lyric_order = collapsed_lyric_sung_sections(lyrics or "")
        self.sung_cursor = 0
        self.visited_sung_count = 0

        req_meter = parse_prompt_meter(style)
        self.target_meter = req_meter if req_meter in LOCKABLE_METERS else None
        self._injected_meter = False
        self.meter_locked = False

        self.target_syllables = est_syllables_multi(lyrics or "")
        self.emitted_vocal_notes = 0
        self._vocal_note_tied = False

        self.header: list[str] = []
        self.voice: str | None = None
        self.error: str | None = None
        self.outro_source: str | None = None
        self.partial = ""
        self.vocal = 0
        self.ins = 0
        self.meter_switches = 0
        self.injections = 0
        self.ready = False
        self.paired = False
        self.vocal_tie = False
        self.open_tie = False
        self.event: str | None = None

        self.Q_target: float | None = None
        self.Q_total: Fraction | int | None = None
        self.W_close: float | None = None
        self.soft_margin_q: int = 8
        self.earliest_end_q: int = 12
        self.max_outro_bars: int = 8 if self.target_s <= 90 else 12
        self.tempo: int | None = None
        self.unit: Fraction | None = None
        self.active: tuple[int, int] | None = None
        self.elapsed_q = Fraction(0)
        self.meters: dict[str, tuple[int, int]] = {}
        self.end_reason: str | None = None
        self.mask_counts = {"abc_end": 0, "silence": 0, "outro": 0, "meter": 0, "section": 0}

        self.current_section: str | None = None
        self.seen_section = False
        self.section_bars = 0
        self.consec_sung_rest = 0
        self.interlude_count = 0
        self.intro_redirects = 0
        self.interlude_redirects = 0
        self.interlude_exits = 0
        self.outro_delays = 0
        self.key_change_bans = 0
        self.repeat_outro_triggers = 0
        self._last_vocal_line: str | None = None
        self._last_pair_key: tuple[str, str] | None = None
        self.consec_repeat_blocks = 0
        self._in_tail = False
        self._closing_cue_sent = False
        self._last_closing_q: int | None = None
        self._after_closing_cue = False

    @property
    def seen_outro(self) -> bool:
        return self.outro_source is not None

    @property
    def R(self):
        return self.Q_total - self.elapsed_q if self.Q_total is not None else float("inf")

    @property
    def remaining_s(self) -> float:
        if self.Q_total is None or not self.tempo:
            return float("inf")
        return float(self.R) * 60.0 / float(self.tempo)

    def lyrics_mostly_done(self) -> bool:
        return self.target_syllables <= 0 or self.emitted_vocal_notes >= 0.88 * self.target_syllables

    def _rem_syl_per_s(self) -> float:
        rem_syl = max(0.0, float(self.target_syllables) - float(self.emitted_vocal_notes))
        if rem_syl <= 0.0:
            return 0.0
        rs = self.remaining_s
        if rs <= 0.0:
            return float("inf")
        return rem_syl / rs

    def _is_tight_lyrics(self) -> bool:
        if self.target_syllables <= 0:
            return False
        base_tight = (self.target_syllables / max(1.0, self.target_s)) > 1.25
        if base_tight:
            return True
        return (not self.lyrics_mostly_done()) and (self._rem_syl_per_s() > 1.45)

    def _intro_cap(self) -> int | None:
        if not self.duration_control:
            return None
        if self._is_tight_lyrics():
            if self.target_s <= 75:
                return 2
            if self.target_s <= 150:
                return 4
        if "intro" in self.lyric_headers:
            return None
        if self.target_s <= 55:
            return 2
        if self.target_s <= 90:
            return 4
        return None

    def _interlude_cap(self) -> int:
        return 4 if self.target_s <= 90 else 8

    def _max_interludes(self) -> int:
        if self.target_s <= 55:
            return 0 if self._is_tight_lyrics() else 1
        if self.target_s <= 120:
            return 2 if "interlude" in self.lyric_headers else 1
        return 2

    def _interlude_allowed(self) -> bool:
        if self.interlude_count >= self._max_interludes():
            return False
        if self._is_tight_lyrics() and not self.lyrics_mostly_done():
            # Allow only if prompt explicitly asks for [Interlude] AND ample time remains.
            if not ("interlude" in self.lyric_headers and self._rem_syl_per_s() <= 1.2):
                return False
        if self.R <= self.W_close:
            return False
        if not self.lyrics_mostly_done() and self.R <= 24:
            return False
        return True

    def _max_redirects(self) -> int:
        return 1 if self.target_s <= 90 else 2

    def _max_exits(self) -> int:
        return 1 if self.target_s <= 90 else 2

    def _advance_sung_cursor(self, sec: str) -> None:
        if sec not in SUNG:
            return
        self.visited_sung_count += 1
        # Advance monotonically to match earliest occurrence at or after current cursor.
        for idx in range(self.sung_cursor, len(self.lyric_order)):
            if self.lyric_order[idx] == sec:
                self.sung_cursor = idx + 1
                return

    def _next_sung_section(self) -> str | None:
        if self.lyric_order and self.sung_cursor < len(self.lyric_order):
            return self.lyric_order[self.sung_cursor]
        if self.lyric_order and self.lyrics_mostly_done():
            return None
        if self.lyric_order:
            return self.lyric_order[-1]
        return "verse" if self.visited_sung_count == 0 else "chorus"

    def _commit_outro(self, source: str) -> str:
        """GPT P0 #3: atomic outro state mutation (never rolled back)."""
        self.ready = False
        self.outro_source = source
        self.current_section = "outro"
        self.seen_section = True
        self.section_bars = 0
        self.consec_sung_rest = 0
        self.event = "outro"
        self.injections += 1
        if self.clocked:
            return f"%{format_section_cue(self.remaining_s)} outro\n"
        return "% outro\n"

    def _emit_section(self, name: str) -> str:
        sec = name.lower().replace("prechorus", "pre-chorus")
        if sec == "outro":
            return self._commit_outro("injected")
        self.event = "section_redirect"
        self.injections += 1
        self.current_section = sec
        self.seen_section = True
        self.section_bars = 0
        self.consec_sung_rest = 0
        self.ready = False
        if sec in ("interlude", "instrumental"):
            self.interlude_count += 1
        elif sec in SUNG:
            self._advance_sung_cursor(sec)
        if self.clocked:
            return f"%{format_section_cue(self.remaining_s)} {sec}\n"
        return f"% {sec}\n"

    def _header_or_music_line(self, line: str) -> bool:
        self.ready = self.paired = False
        if len(self.header) < 8:
            self.header.append(line)
            if len(self.header) == 8:
                q = re.fullmatch(r"Q:1/4=([1-9]\d*)", self.header[4])
                if not q or not line.startswith("K:") or not self.header[2].startswith("M:"):
                    raise ValueError("bad native header")
                self.tempo = int(q.group(1))
                self.unit = Fraction(self.header[3][2:])
                self.meters = dict.fromkeys(("Vocal", "Ins"), dp.meter_value(self.header[2][2:]))
                self.active = self.meters["Ins"]
                self.Q_target = self.target_s * self.tempo / 60.0
                self.Q_total = max(8, round(Fraction(str(self.target_s)) * self.tempo / 60))
                self.W_close = min(32.0, float(self.Q_total) / 4.0)
                self.soft_margin_q = min(24, max(8, round(0.06 * float(self.Q_total))))
                max_early_q = max(8, round(min(10.0, 0.06 * self.target_s) * self.tempo / 60.0))
                self.earliest_end_q = min(max_early_q, min(36, max(12, round(0.10 * float(self.Q_total)))))
                return True
            return False
        if line.startswith("%"):
            if _OUTRO_LINE_V9.match(line) and not self.seen_outro:
                self.outro_source = "natural"
                self.current_section = "outro"
                self.seen_section = True
                self.section_bars = 0
                self.consec_sung_rest = 0
            return False
        if line in ("V: Vocal", "V: Ins"):
            expected = "Vocal" if self.vocal == self.ins else "Ins"
            if self.voice or line[3:] != expected:
                raise ValueError(f"expected V: {expected}")
            self.voice = expected
            return False
        if not self.voice:
            raise ValueError("missing voice")
        if line.startswith("K:"):
            return False
        if line.startswith("M:"):
            self.meters[self.voice] = dp.meter_value(line[2:])
            return False
        bars = dp.count_bars(line)
        tied = line[:-1].rstrip().endswith("-")
        if self.voice == "Vocal":
            self.vocal += bars
            self.vocal_tie = tied
            self._last_vocal_line = line
        else:
            self.ins += bars
            meter = self.meters["Ins"]
            if self.ins != self.vocal or meter != self.meters["Vocal"]:
                raise ValueError("voices differ in meter or measure count")
            self.meter_switches += int(self.active != meter)
            self.active = meter
            n, d = meter
            self.elapsed_q += Fraction(4 * n * bars, d)
            self.paired = True
            self.ready = not (self.vocal_tie or tied)
            pair_key = (
                re.sub(r"\s+", "", self._last_vocal_line or ""),
                re.sub(r"\s+", "", line),
            )
            if pair_key == self._last_pair_key:
                self.consec_repeat_blocks += 1
            else:
                self._last_pair_key = pair_key
                self.consec_repeat_blocks = 1
        self.voice = None
        return self.paired

    def _ban_boundary_tie(self) -> bool:
        if not self.duration_control or self.Q_total is None:
            return False
        if self.voice == "Vocal":
            thr = 8 if not self.lyrics_mostly_done() else max(16, self.soft_margin_q)
            return self.R <= thr
        if self.voice != "Ins" or self.vocal_tie:
            return False
        needed = self.vocal - self.ins
        if needed <= 0 or _partial_bars(self.partial) < needed - 1:
            return False
        n, d = self.meters["Ins"]
        next_r = self.R - Fraction(4 * n * needed, d)
        if next_r <= max(8, self.soft_margin_q):
            return True
        if self.seen_outro and self.section_bars + needed >= 2 and next_r <= self.earliest_end_q:
            return True
        cap = self._intro_cap()
        if cap is not None and self.current_section == "intro" and self.section_bars + needed >= cap and next_r > self.W_close:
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
            and next_r > self.W_close
            and self.interlude_exits < self._max_exits()
        ):
            return True
        return False

    def _closing_cue_if_due(self) -> str:
        """Emit standalone `% [left=XXs]\\n` cue whenever remaining_s <= 8s (incl. <=0s!)."""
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
        return format_closing_cue(rs)

    def _consume(self, line: str) -> str:
        # Incrementally track pitched vocal noteheads before state update.
        if (
            len(self.header) >= 8
            and self.voice == "Vocal"
            and line
            and not line.startswith(("L:", "Q:", "M:", "K:", "%"))
        ):
            added, self._vocal_note_tied = vocal_notes_in_line(line, self._vocal_note_tied)
            self.emitted_vocal_notes += added

        # Update section tracking on header lines before base parsing.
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

        # Mid-song L:/Q: handling (rare).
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

        # Upgrade 1: Header M: meter lock immediately after T:.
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

        # Pure passive clocked mode (`r11_clock_only` T1 eval): only emit closing cue, never redirect/cut!
        if self.mode == "r11_clock_only":
            return self._closing_cue_if_due()

        if not self.duration_control:
            return ""

        # If we don't have a clean barline boundary (open tie), wait.
        if not self.ready or bars <= 0:
            return ""

        n, d = self.meters["Ins"]
        block_q = Fraction(4 * n * 4, d)

        # 1. Guaranteed outro entry (atomic, NO jump-window skip!).
        if not self.seen_outro:
            close_trigger_q = max(block_q + 4, Fraction(self.soft_margin_q))
            if self.lyrics_mostly_done() and self.R <= close_trigger_q:
                return self._commit_outro("injected")
            if not self.lyrics_mostly_done():
                if self.R <= 8:
                    # Even if a 4-bar jump pushed R past 2q or below 0q, STILL give a 2-4 bar outro!
                    return self._commit_outro("injected")
                if self.R <= close_trigger_q:
                    self.outro_delays += 1
            # Repeat-block circuit breaker: stop looping when lyrics done & near target,
            # or runaway >=3 identical consecutive blocks inside extended window.
            if (
                (self.consec_repeat_blocks >= 2 and self.lyrics_mostly_done() and self.R <= max(36, 2.5 * self.soft_margin_q))
                or (self.consec_repeat_blocks >= 3 and self.R <= max(48, 3.0 * self.soft_margin_q))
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

        # 4. Long-interlude exit redirect (monotonic next unvisited section!).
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

        # 5. Clocked standalone closing cue (after outro/body blocks near end).
        return self._closing_cue_if_due()

    def feed(self, piece: str) -> str:
        """Consume newly generated text, returning any forced suffix to inject."""
        self.event = None
        if self.error or not piece:
            return ""
        self._after_closing_cue = False
        # In clocked modes, inject `[left=XXs]` right after `%` at a fresh line boundary.
        if (
            self.clocked
            and not self.partial
            and piece == "%"
            and len(self.header) >= 8
            and self.Q_total is not None
            and not self.open_tie
            and not self.voice
        ):
            self.partial = "%"
            self.ready = False
            self.event = "section_cue"
            self.injections += 1
            return format_section_cue(self.remaining_s)
        self.partial += piece
        self.ready = False
        try:
            while "\n" in self.partial:
                line, self.partial = self.partial.split("\n", 1)
                forced = self._consume(line.rstrip("\r"))
                if forced:
                    if self.partial:
                        raise ValueError("BPE token crosses guard boundary")
                    return forced
            if self.partial:
                self.ready = False
        except (ValueError, OverflowError, ZeroDivisionError) as exc:
            self.error, self.ready = str(exc), False
        return ""

    def _eos_eligible(self) -> bool:
        """GPT P0 #1: require clean paired barline boundary for EVERY sampled EOS."""
        if not self.duration_control:
            return True
        if self.error or self.partial or not self.ready or self.voice is not None:
            return False
        if self.seen_outro and self.section_bars >= 2 and self.R <= self.earliest_end_q:
            return True
        if self.lyrics_mostly_done() and self.R <= self.soft_margin_q:
            return True
        return False

    def mask_end(self, step: int, limit: int) -> bool:
        self._in_tail = step >= limit - 128
        if not self.duration_control or self.error:
            return False
        if self._in_tail:
            # Safety valve releases ABC_END ONLY (P0 #2 keeps terminal outro & K: bans!).
            return False
        return not self._eos_eligible()

    def bans(self) -> tuple[int, ...]:
        if self.error or len(self.header) < 8:
            return ()
        v = r11_vocab()
        ids: set[int] = set()

        # GPT P0 #2: Terminal outro lock persists even inside the final 128-token tail!
        if self.duration_control and self.seen_outro and self.voice is None and self.partial == "":
            ids.update(v["percent_all"])
        elif self.clocked and self.voice is None and self.partial == "":
            # GPT P0 #4: prevent multi-char tokens straddling `%` and section cue.
            ids.update(v["percent_cross"])

        # Mid-song K: ban persists even inside tail (eliminates voice key-change errors).
        if self.voice and self.partial == "":
            if self.mode != "r11_clock_only":
                ids.update(v["key_change"])
                self.key_change_bans += 1
            if self.duration_control and not self._in_tail:
                ids.update(v["meter"])

        # Prevent bare section name (e.g. " chorus") without "%" right after standalone "% [left=XXs]\n".
        if self.clocked and self._after_closing_cue and self.voice is None and self.partial == "":
            for k in ("verse", "chorus", "pre-chorus", "bridge", "intro", "interlude", "outro", "silence"):
                ids.update(v[k])

        if self._in_tail or self.mode == "r11_clock_only":
            return tuple(sorted(ids))

        if self.partial.startswith("%") and not self.partial[1:].strip():
            # After `%`, apply section bans.
            early = (
                (self.R > self.W_close) or (not self.lyrics_mostly_done() and self.R > 8)
                if self.duration_control
                else False
            )
            ids.update(section_bans(self.forbidden, early))
            if self.seen_outro:
                # Never allow ANY new section after outro (hard lock!).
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

    def mask(self, scores, step: int, limit: int) -> None:
        if self.mask_end(step, limit):
            scores[..., dp.ABC_END] = -float("inf")
            self.mask_counts["abc_end"] += 1
        banned = self.bans()
        if banned:
            scores[..., list(banned)] = -float("inf")
            if self.partial.startswith("%"):
                self.mask_counts["silence"] += 1
                self.mask_counts["outro"] += int(self.R > self.W_close)
                self.mask_counts["section"] += int(bool(self.forbidden))
            else:
                self.mask_counts["meter"] += 1

    def sampled_end(self, step: int, limit: int) -> None:
        if self.error:
            self.end_reason = "error_release"
        elif self.duration_control and step >= limit - 128 and not self._eos_eligible():
            self.end_reason = "safety_valve"
        else:
            self.end_reason = "sampled_abc_end"

    def force_end(self) -> bool:
        """Delayed guillotine safety floor — only fires after outro gave eligible EOS draws."""
        if not self.duration_control:
            return False
        if self.error or self.partial or not self.ready or self.voice is not None:
            return False
        if self.seen_outro:
            return self.section_bars >= 2 and (
                self.R <= -self.soft_margin_q or self.section_bars >= self.max_outro_bars
            )
        return self.R <= -2 * self.soft_margin_q

    def report(self) -> dict:
        return {
            "mode": self.mode,
            "Q_target": self.Q_target,
            "Q_total": float(self.Q_total) if self.Q_total is not None else None,
            "elapsed_q": float(self.elapsed_q),
            "clock_injections": self.injections,
            "meter_switches": self.meter_switches,
            "bars": self.ins,
            "mask_counts": dict(self.mask_counts),
            "seen_outro": self.seen_outro,
            "outro_source": self.outro_source,
            "guard_error": self.error,
            "end_reason": self.end_reason or "token_limit",
            "clean_end": self.ready,
            "intro_redirects": self.intro_redirects,
            "interlude_redirects": self.interlude_redirects,
            "interlude_exits": self.interlude_exits,
            "interlude_count": self.interlude_count,
            "meter_locked": self.meter_locked,
            "target_meter": self.target_meter,
            "emitted_vocal_notes": self.emitted_vocal_notes,
            "target_syllables": self.target_syllables,
            "outro_delays": self.outro_delays,
            "key_change_bans": self.key_change_bans,
            "consec_repeat_blocks": self.consec_repeat_blocks,
            "repeat_outro_triggers": self.repeat_outro_triggers,
            "closing_cue_sent": self._closing_cue_sent,
            "soft_margin_q": self.soft_margin_q,
        }
