"""Clock events are emitted after the native token that owns the boundary."""
import re
from functools import lru_cache
from fractions import Fraction

import r4_common
import duration_planner as dp
from r2_guard import OUTRO, SILENCE, R2ClockGuard


def budget(q):
    return f"% [budget: {q}q]\n"


def inline(q):
    return f" [left={q}q]"


def closing(q):
    return "%" + inline(q) + "\n"


def outro(q):
    return "%" + inline(q) + " outro\n"


class R4ClockGuard(R2ClockGuard):
    """Keep native text in the parser. Never feed a prefilled clock back as music."""

    def __init__(self, target_s, mode="clock_only", lyrics=None, use_section_guard=True):
        if mode not in ("clock_only", "r4_guard_v2", "base_guard_v3"):
            raise ValueError(mode)
        super().__init__(target_s, "clock_only")
        self.mode = mode
        self.guarded = mode != "clock_only"
        self.clocked = mode != "base_guard_v3"
        headers = section_names(lyrics or "")
        self.forbidden = tuple(sorted(SUNG - headers)) if use_section_guard and headers else ()
        self.mask_counts.update(meter=0, section=0)
        self.after_close = self.open_tie = False
        self.skipped_ties = 0
        self.event = None
        self.tempo = self.unit = None

    @property
    def R(self):
        return self.Q_total - self.elapsed_q if self.Q_total is not None else float("inf")

    @property
    def left(self):
        return max(0, round(self.R))

    def _emit(self, event, text):
        if not self.clocked:
            return "% outro\n" if event == "outro" else ""
        self.event = event
        self.injections += 1
        return text

    def _consume(self, line):
        if len(self.header) < 8:
            if not super()._line(line):
                return ""
            self.tempo = int(self.header[4].split("=")[1])
            self.unit = Fraction(self.header[3][2:])
            self.active = self.meters["Ins"]
            self.Q_total = round(Fraction(self.target_s * self.tempo, 60))
            self.W_close = min(32, self.Q_total / 4)
            return self._emit("budget", budget(self.Q_total))
        # Count expanded bars in quarter notes, independently of note unit L.
        # Native scoring accepts only header L/Q. Streaming can also track a
        # new tempo by carrying the unspent time at the new quarter-note rate.
        if line.startswith(("L:", "Q:")):
            self.ready = False
            if line.startswith("L:"):
                self.unit = Fraction(line[2:])
            else:
                match = re.fullmatch(r"Q:1/4=([1-9]\d*)", line)
                if not match:
                    raise ValueError("invalid quarter tempo")
                tempo = int(match[1])
                self.Q_total = self.elapsed_q + self.R * Fraction(tempo, self.tempo)
                self.tempo = tempo
            return ""
        if not super()._line(line):
            return ""
        self.open_tie = not self.ready
        if not self.ready or not 0 <= self.R <= 16:
            return ""
        if self.guarded and not self.seen_outro and 0 < self.R <= self.W_close / 2:
            self.ready = False
            self.outro_source = "injected"
            return self._emit("outro", outro(self.left))
        if not self.clocked:
            return ""
        self.after_close = True
        return self._emit("closing", closing(self.left))

    def feed(self, piece):
        self.event = None
        if self.error or not piece:
            return ""
        just_closed, self.after_close = self.after_close, False
        if not self.partial and piece == "%" and self.Q_total is not None:
            self.partial = "%"
            self.ready = False
            if self.open_tie:
                self.skipped_ties += 1
            elif not just_closed:
                return self._emit("section", inline(self.left))
            return ""
        self.partial += piece
        self.ready = False
        try:
            while "\n" in self.partial:
                line, self.partial = self.partial.split("\n", 1)
                forced = self._consume(line.rstrip("\r"))
                if forced:
                    if self.partial:
                        raise ValueError("BPE token crosses clock boundary")
                    return forced
            if self.partial:
                self.ready = False
        except (ValueError, OverflowError, ZeroDivisionError) as exc:
            self.error, self.ready = str(exc), False
        return ""

    def bans(self):
        if not self.guarded or len(self.header) < 8:
            return ()
        if self.voice and self.partial in ("", "M"):
            return vocab()["colon" if self.partial else "meter"]
        if self.partial.startswith("%") and not self.partial[1:].strip():
            return section_bans(self.forbidden, self.R > self.W_close)
        return ()

    def mask(self, scores, step, limit):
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

    def mask_end(self, step, limit):
        return self.guarded and (not self.ready or self.R > 8)

    def sampled_end(self, step, limit):
        self.end_reason = "sampled_abc_end"

    def report(self):
        result = super().report()
        if self.Q_total is not None and isinstance(self.Q_total, Fraction):
            result["Q_total"] = float(self.Q_total)
        return {**result, "tie_section_skips": self.skipped_ties}


SUNG = frozenset(("verse", "chorus", "pre-chorus", "bridge"))


def section_names(lyrics):
    return {s.lower().replace("prechorus", "pre-chorus") for s in
            re.findall(r"\[\s*([a-zA-Z-]+)\s*\]", lyrics)}


@lru_cache(None)
def vocab():
    from r2_protocol import tokenizer
    tok = tokenizer()
    starts = {s: [] for s in (*SUNG, "meter", "colon", "silence", "outro")}
    names = {k: ("pre" if k == "pre-chorus" else k) for k in SUNG | {"silence", "outro"}}
    for i in range(tok._enc.n_vocab):
        piece = tok.decode([i])
        if piece.startswith("M:"):
            starts["meter"].append(i)
        if piece.startswith(":"):
            starts["colon"].append(i)
        lower = piece.lstrip(" ").casefold()
        for name, prefix in names.items():
            if lower.startswith(prefix):
                starts[name].append(i)
    # Include split spellings such as " Out" + "ro", but never ban a bare space.
    for name, prefix in names.items():
        for word in (prefix, prefix.title(), prefix.upper(), name, name.title(), name.upper()):
            for space in ("", " "):
                token = tok.encode(space + word)[0]
                if tok.decode([token]).strip():
                    starts[name].append(token)
    return {k: tuple(set(v)) for k, v in starts.items()}


@lru_cache(None)
def section_bans(forbidden, early):
    ids = set(SILENCE + (OUTRO if early else ()))
    for name in (*forbidden, "silence", *(("outro",) if early else ())):
        ids.update(vocab()[name])
    return tuple(sorted(ids))
