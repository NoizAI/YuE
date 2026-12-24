"""R4 quarter-note clock with recoverable R5 guard masks."""
from functools import lru_cache

import r5_common  # Register the shared duration-control imports.
from r4_guard import (R4ClockGuard, SUNG, section_names, section_bans, vocab as r4_vocab,
                      closing, budget, inline, outro)
from r4_protocol import tokenizer


@lru_cache(None)
def r5_vocab():
    tok = tokenizer()
    meter = tuple(i for i in range(tok._enc.n_vocab)
                  if tok.decode([i]).lstrip(" \t").startswith("M"))
    return {**r4_vocab(), "meter": meter}


class R5ClockGuard(R4ClockGuard):
    def __init__(self, target_s, mode="clock_only", lyrics=None, use_section_guard=True):
        if mode not in ("clock_only", "r5_guard_v1", "base_guard_v4"):
            raise ValueError(mode)
        super().__init__(target_s, "clock_only", lyrics, use_section_guard)
        self.mode = mode
        self.guarded = mode != "clock_only"
        self.clocked = mode != "base_guard_v4"
        self._in_tail = False

    def mask_end(self, step, limit):
        # R4.mask calls this before bans() on every draw, including the safety window.
        self._in_tail = step >= limit - 128
        return self.guarded and not self.error and step < limit - 128 and (not self.ready or self.R > 8)

    def bans(self):
        if not self.guarded or self.error or self._in_tail or len(self.header) < 8:
            return ()
        if self.voice and self.partial == "":
            return r5_vocab()["meter"]
        if self.partial.startswith("%") and not self.partial[1:].strip():
            return section_bans(self.forbidden, self.R > self.W_close)
        return ()

    def sampled_end(self, step, limit):
        if self.error:
            self.end_reason = "error_release"
        elif self.guarded and step >= limit - 128 and (not self.ready or self.R > 8):
            self.end_reason = "safety_valve"
        else:
            self.end_reason = "sampled_abc_end"

    def force_end(self):
        return self.guarded and not self.error and self.ready and self.R <= 0
