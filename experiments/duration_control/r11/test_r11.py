"""Pure-Python unit tests for Guard-v9, R11 seconds cues, Bo v11, and T4 v11 (GPT P0/P1 fixes)."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import r11_common as c  # noqa: E402
import r11_guard as rg  # noqa: E402
from r11_audio import apply_cosine_fadeout  # noqa: E402


FAKE_VOCAB = {
    "verse": (10,), "chorus": (11,), "pre-chorus": (12,), "bridge": (13,),
    "meter": (14,), "key_change": (15,), "silence": (16,), "outro": (17,),
    "intro": (18,), "interlude": (19,), "tie": (20,),
    "percent_all": (21, 22), "percent_cross": (22,),
}


def _feed_hdr(g, bpm=120, meter="4/4"):
    g.feed("X:1\n")
    g.feed("T:\n")
    if meter:
        g.feed(f"M:{meter}\n")
    for ln in ("L:1/4\n", f"Q:1/4={bpm}\n", 'V: Vocal clef=treble name="Vocal Melody" snm="Vocal"\n', 'V: Ins clef=treble name="Ins Melody" snm="Inst."\n', "K:C\n"):
        g.feed(ln)


class TestR11(unittest.TestCase):
    def test_terminal_outro_lock_persists_in_tail(self):
        with patch.object(rg, "r11_vocab", return_value=FAKE_VOCAB), patch.object(rg, "section_bans", return_value=(16,)):
            g = rg.GuardV9(60, "base_guard_v9", "[Verse]\nhello\n[Chorus]\nworld", style="English, Pop, 120 BPM, 4/4")
            _feed_hdr(g, bpm=120, meter=None)
            g.feed("% verse\n")
            g.feed("V: Vocal\n")
            g.feed("C4 D4 E4 F4|\n")
            g.feed("V: Ins\n")
            g.feed("C4 D4 E4 F4|\n")
            g.feed("% outro\n")
            self.assertTrue(g.seen_outro)
            # Even inside final 128-token tail, percent_all MUST stay banned (GPT P0 #2)!
            self.assertTrue(g.mask_end(4000, 4096) is False)
            bans = set(g.bans())
            self.assertTrue({21, 22}.issubset(bans))

    def test_eos_requires_ready_boundary(self):
        g = rg.GuardV9(60, "base_guard_v9", "[Verse]\nhi", style="English, Pop, 120 BPM, 4/4")
        _feed_hdr(g, bpm=120, meter=None)
        g.feed("% outro\n")
        g.section_bars = 4
        g.elapsed_q = 120
        g.ready = False  # e.g., open tie or mid-voice!
        self.assertFalse(g._eos_eligible())
        self.assertFalse(g.force_end())
        g.ready = True
        self.assertTrue(g._eos_eligible())

    def test_outro_delay_never_skips_to_mid_verse_cut(self):
        lyrics = "[Verse]\n" + "一二三四五六七八九十\n" * 3
        g = rg.GuardV9(60, "base_guard_v9", lyrics, style="Mandarin, Pop, 120 BPM, 4/4")
        _feed_hdr(g, bpm=120, meter=None)
        g.feed("% verse\n")
        # 24 bars = 96q -> R=24q. Add 4 bars => 28 bars = 112q -> R=8q, lyrics incomplete -> MUST inject % outro\n!
        out = ""
        for i in range(7):
            g.feed("V: Vocal\n")
            g.feed("C4|Z3|\n")
            g.feed("V: Ins\n")
            out = g.feed(f"{'CDEFGAB'[i]}4|Z3|\n")
        self.assertEqual(out, "% outro\n")
        self.assertTrue(g.seen_outro)
        # Immediately after outro injected, force_end MUST be False (guaranteed EOS draw first!)
        self.assertFalse(g.force_end())

    def test_lyric_pressure_bans_interlude_and_handles_zero_rem_s(self):
        lyrics = "[Verse]\n" + "一二三四五六七八九十\n" * 10
        g = rg.GuardV9(45, "base_guard_v9", lyrics, style="Mandarin, Pop, 120 BPM, 4/4")
        _feed_hdr(g, bpm=120, meter=None)
        self.assertTrue(g._is_tight_lyrics())
        self.assertFalse(g._interlude_allowed())
        # Force R <= 0 -> must NOT divide by zero!
        g.elapsed_q = 100
        self.assertEqual(g._rem_syl_per_s(), float("inf"))

    def test_anti_ping_pong_caps_interludes_and_advances_cursor(self):
        lyrics = "[Verse]\na b\n[Chorus]\nc d\n[Verse]\ne f\n[Chorus]\ng h"
        g = rg.GuardV9(270, "base_guard_v9", lyrics, style="English, Pop, 120 BPM, 4/4")
        _feed_hdr(g, bpm=120, meter=None)
        self.assertEqual(g._max_interludes(), 2)
        g.feed("% verse\n")
        g.feed("% chorus\n")
        self.assertEqual(g._next_sung_section(), "verse")  # Verse 2, NOT hardcoded chorus!
        # Detect consecutive identical paired blocks while R=58q (above close_trigger=24q, inside 2.5*soft_margin=60q)
        g.emitted_vocal_notes = 100
        g.elapsed_q = 450
        for _ in range(2):
            g.feed("V: Vocal\n")
            g.feed("C4|D4|E4|F4|\n")
            g.feed("V: Ins\n")
            out = g.feed("G4|G4|G4|G4|\n")
        self.assertEqual(g.consec_repeat_blocks, 2)
        self.assertEqual(out, "% outro\n")

    def test_r11_clock_only_emits_section_and_0s_closing_even_negative_R(self):
        g = rg.GuardV9(30, "r11_clock_only", "[Verse]\nhello\n[Chorus]\nworld", style="English, Pop, 120 BPM, 4/4")
        _feed_hdr(g, bpm=120, meter="4/4")
        self.assertEqual(g.Q_total, 60)
        cue = g.feed("%")
        self.assertEqual(cue, " [left=30s]")
        g.feed(" verse\n")
        # Jump past target (16 bars = 64q = 32s, R = -4q = -2s!) -> MUST still emit % [left=0s]\n!
        for i in range(4):
            g.feed("V: Vocal\n")
            g.feed("C4|D4|E4|F4|\n")
            g.feed("V: Ins\n")
            out = g.feed("C4|D4|E4|F4|\n")
        self.assertEqual(out, "% [left=0s]\n")
        raw = (
            "X:1\nT:\nM:4/4\nL:1/4\nQ:1/4=120\n"
            'V: Vocal clef=treble name="Vocal Melody" snm="Vocal"\n'
            'V: Ins clef=treble name="Ins Melody" snm="Inst."\nK:C\n'
            "% [left=30s] verse\nV: Vocal\nC4|\nV: Ins\nC4|\n% [left=0s]\n"
        )
        clean = c.strip_r11_text_only(raw)
        self.assertNotIn("[left=", clean)
        self.assertIn("% verse\n", clean)

    def test_bo_score_v11_duration_tier_and_structure(self):
        p = {"target_s": 105, "style": "English, Folk, 99 BPM, 3/4", "lyrics": "[Verse]\nhi\n[Chorus]\nbye"}
        good = {
            "abc_valid": True, "truncated": False, "T_abc": 105.0, "end_reason": "sampled_abc_end",
            "outro_source": "natural", "stripped_abc": "M:3/4\nQ:1/4=99\n% verse\nV: Vocal\nC3|\n% chorus\nV: Vocal\nD3|\n% outro\nV: Vocal\nZ|\n",
            "motif_repetition": 0.30, "vocal_sung_pct": 0.80, "max_consec_sung_rest": 1, "note_syl_ratio": 1.0, "mean_base_nll": 0.3,
        }
        sao = dict(good, stripped_abc="M:3/4\nQ:1/4=99\n% verse\n% chorus\n% outro\n% chorus\nV: Vocal\nC3|\n")
        miss_30s = dict(good, T_abc=135.0)
        self.assertLess(c.aesthetic_bo_score_v11(p, good), c.aesthetic_bo_score_v11(p, sao))
        # Duration-feasible good (tier 0) MUST beat severe 30s miss (tier 1) even with structure gap!
        self.assertLess(c.aesthetic_bo_score_v11(p, sao), c.aesthetic_bo_score_v11(p, miss_30s))

    def test_t4_v11_and_fadeout(self):
        lo, hi = c.t4_frame_limits_v11(155.0, target_s=150.0)
        # Upper frame must NOT exceed target_s + 6% (=159.0s -> ~3976 frames)
        self.assertLessEqual((1920 * hi - 64) / 48000, 159.1)
        self.assertLess(lo, hi)
        wav = np.ones((96000, 2), dtype=np.float32)
        faded = apply_cosine_fadeout(wav, 48000, 1.5)
        self.assertAlmostEqual(float(faded[0, 0]), 1.0, places=4)
        self.assertAlmostEqual(float(faded[-1, 0]), 0.0, places=4)

    def test_closing_cue_bans_bare_section_in_clock_only_and_guard(self):
        with patch.object(rg, "r11_vocab", return_value=FAKE_VOCAB), patch.object(rg, "section_bans", return_value=(16,)):
            for mode in ("r11_clock_only", "r11_guard_v9"):
                g = rg.GuardV9(30, mode, "[Verse]\nhello\n[Chorus]\nworld", style="English, Pop, 120 BPM, 4/4")
                self.assertTrue(g.guarded)
                _feed_hdr(g, bpm=120, meter="4/4" if mode == "r11_clock_only" else None)
                g.feed("% verse\n")
                for _ in range(4):
                    g.feed("V: Vocal\n")
                    g.feed("C4|D4|E4|F4|\n")
                    g.feed("V: Ins\n")
                    out = g.feed("C4|D4|E4|F4|\n")
                if mode == "r11_clock_only":
                    self.assertEqual(out, "% [left=0s]\n")
                    self.assertTrue(g._after_closing_cue)
                    bans = set(g.bans())
                    self.assertTrue({10, 11, 12, 13, 16, 17, 18, 19}.issubset(bans))
                    g.feed("%")
                    self.assertFalse(g._after_closing_cue)
                else:
                    # Directly verify _after_closing_cue triggers bare-section bans in guarded mode too.
                    g._after_closing_cue = True
                    g.voice = None
                    g.partial = ""
                    bans = set(g.bans())
                    self.assertTrue({10, 11, 12, 13, 16, 17, 18, 19}.issubset(bans))

    def test_verse_only_allows_chorus_and_early_end_capped(self):
        g = rg.GuardV9(105, "base_guard_v9", "[Verse]\nline 1\n[Verse]\nline 2", style="Mandarin, Pop, 120 BPM, 4/4")
        self.assertNotIn("chorus", g.forbidden)
        self.assertIn("bridge", g.forbidden)
        self.assertIn("pre-chorus", g.forbidden)

        g_slow = rg.GuardV9(210, "base_guard_v9", "[Verse]\nhi\n[Chorus]\nbye", style="Mandarin, Pop, 126 BPM, 4/4")
        _feed_hdr(g_slow, bpm=126, meter=None)
        # min(10.0, 0.06*210)=10.0s -> 10.0 * 126 / 60 = 21q (capped well below 36q!)
        self.assertLessEqual(g_slow.earliest_end_q, 21)

    def test_runaway_repeat_blocks_ge3_breaker(self):
        lyrics = "[Verse]\n" + "一二三四五六七八九十\n" * 6
        g = rg.GuardV9(270, "base_guard_v9", lyrics, style="Mandarin, Pop, 120 BPM, 4/4")
        _feed_hdr(g, bpm=120, meter=None)
        g.feed("% verse\n")
        g.elapsed_q = 450  # R=90q > 2.5*24=60q, <= 3*24=72q after 3 blocks (48q -> R=42q)
        out = ""
        for _ in range(3):
            g.feed("V: Vocal\n")
            g.feed("C4|D4|E4|F4|\n")
            g.feed("V: Ins\n")
            out = g.feed("G4|G4|G4|G4|\n")
        self.assertEqual(g.consec_repeat_blocks, 3)
        self.assertEqual(out, "% outro\n")
        self.assertEqual(g.repeat_outro_triggers, 1)


if __name__ == "__main__":
    unittest.main()
