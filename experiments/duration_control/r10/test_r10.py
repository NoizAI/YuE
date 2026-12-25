"""Unit tests for R10 Guard-v8, independent seeds, strict 1x BPM, and Bo4 scoring."""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import r10_common as c  # noqa: E402
from r10_guard import R10Guard  # noqa: E402


class TestR10(unittest.TestCase):
    def test_independent_seeds_unique(self):
        panel = c.with_independent_seeds(c.read(c.PROMPTS))
        self.assertEqual(len(panel), 36)
        self.assertEqual(len({p["seed"] for p in panel}), 36)
        panel2 = c.with_independent_seeds(c.read(c.PROMPTS))
        self.assertEqual([p["seed"] for p in panel], [p["seed"] for p in panel2])

    def test_bpm_1x_vs_v10(self):
        s78 = "English, Pop, 78 BPM, 4/4"
        self.assertTrue(c.bpm_1x_matches(s78, "Q:1/4=80\n"))
        self.assertFalse(c.bpm_1x_matches(s78, "Q:1/4=131\n"))
        self.assertFalse(c.bpm_v10_matches(s78, "Q:1/4=157\n"))
        self.assertTrue(c.bpm_v10_matches("Mandarin, Pop, 63 BPM, 4/4", "Q:1/4=126\n"))
        self.assertTrue(c.bpm_v10_matches("English, Country, 180 BPM, 4/4", "Q:1/4=90\n"))

    def test_header_meter_lock(self):
        g = R10Guard(75, "base_guard_v8", "[Verse]\nhello world", style="English, Pop, 92 BPM, 4/4")
        self.assertEqual(g.feed("X:1\n"), "")
        out = g.feed("T:\n")
        self.assertEqual(out, "M:4/4\n")
        self.assertTrue(g.meter_locked)
        self.assertEqual(len(g.header), 3)
        self.assertEqual(g.header[2], "M:4/4")

        # No prompt meter -> no injection.
        g2 = R10Guard(75, "base_guard_v8", "[Verse]\nhello world", style="English, Pop, 92 BPM")
        self.assertEqual(g2.feed("X:1\n"), "")
        self.assertEqual(g2.feed("T:\n"), "")
        self.assertFalse(g2.meter_locked)

    def test_lyric_aware_outro_delay(self):
        # 20 Chinese characters => target_syllables=20, 88% threshold=17.6
        lyrics = "[Verse]\n一二三四五六七八九十\n一二三四五六七八九十"
        g = R10Guard(60, "base_guard_v8", lyrics, style="Mandarin, Pop, 120 BPM, 4/4")
        for ln in ("X:1\n", "T:\n"):
            g.feed(ln)
        for ln in ("L:1/4\n", "Q:1/4=120\n", "V: Vocal\n", "V: Ins\n", "K:C\n"):
            g.feed(ln)
        self.assertEqual(g.Q_total, 120.0)
        # Emit 7 bars x 4 bars = 28 bars (112q, R=8q? No: 1 bar in 4/4 = 4q!)
        # 27 bars = 108q -> R=12q (inside old 16q outro window!), with only 27 notes? No, emit 27 whole notes -> >20!
        # Better: emit 27 bars of mostly rests (only 8 vocal notes total!).
        g.feed("% verse\n")
        for i in range(6):
            g.feed("V: Vocal\n")
            g.feed("C4|Z3|\n" if i == 0 else "Z4|\n")
            g.feed("V: Ins\n")
            g.feed("C4|Z3|\n")
        # 24 bars = 96q, R=24q
        g.feed("V: Vocal\n")
        g.feed("Z3|\n")
        g.feed("V: Ins\n")
        out = g.feed("Z3|\n")
        # Now 27 bars = 108q -> R=12q; only 1 vocal note emitted -> MUST delay % outro!
        self.assertEqual(out, "")
        self.assertGreaterEqual(g.outro_delays, 1)
        self.assertFalse(g.seen_outro)
        # One more bar -> 28 bars = 112q -> R=8q -> NOW inject crisp 2-bar outro!
        g.feed("V: Vocal\n")
        g.feed("Z|\n")
        g.feed("V: Ins\n")
        out2 = g.feed("Z|\n")
        self.assertEqual(out2, "% outro\n")
        self.assertTrue(g.seen_outro)

    def test_bo_score_prefers_complete_lyrics_and_1x_bpm(self):
        prompt = {
            "target_s": 75,
            "style": "Mandarin, Pop, 92 BPM, 4/4",
            "lyrics": "[Verse]\n" + "一二三四五六七八九十\n" * 9,
        }
        good = {
            "abc_valid": True, "truncated": False, "T_abc": 75.0, "seen_outro": True,
            "stripped_abc": "M:4/4\nQ:1/4=92\n% verse\n% outro\n",
            "motif_repetition": 0.35, "vocal_sung_pct": 0.80, "max_consec_sung_rest": 1,
            "note_syl_ratio": 1.00, "mean_base_nll": 0.30, "outro_source": "natural",
        }
        starved = dict(good, note_syl_ratio=0.68)
        double_bpm = dict(good, stripped_abc="M:4/4\nQ:1/4=184\n% verse\n% outro\n")
        self.assertLess(c.aesthetic_bo_score_v10(prompt, good), c.aesthetic_bo_score_v10(prompt, starved))
        self.assertLess(c.aesthetic_bo_score_v10(prompt, good), c.aesthetic_bo_score_v10(prompt, double_bpm))

    def test_vocal_notes_in_line_ties(self):
        n1, t1 = c.vocal_notes_in_line('"C"C2-C2 D2 E2-|', False)
        self.assertEqual(n1, 3)
        self.assertTrue(t1)
        n2, t2 = c.vocal_notes_in_line('E2 F2|', t1)
        self.assertEqual(n2, 1)
        self.assertFalse(t2)


if __name__ == "__main__":
    unittest.main()
