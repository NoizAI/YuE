"""Offline unit tests for R8 Guard-v7, multilingual note ratios, build gates, and nat_end weights."""
import sys
import unittest
from fractions import Fraction
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import r8_common as c8  # noqa: E402
from r8_guard import R8Guard  # noqa: E402
import r8_build_data as b8  # noqa: E402
import r8_gen_data as g8  # noqa: E402
from r8_train_lora import annotate_r8  # noqa: E402

HEADER = [
    "X:1",
    "T:Test",
    "M:4/4",
    "L:1/8",
    "Q:1/4=120",
    "V: Vocal clef=treble",
    "V: Ins clef=treble",
    "K:C",
]


def mock_vocab():
    return {
        "meter": (10,),
        "intro": (20,),
        "interlude": (30,),
        "tie": (40,),
        "verse": (50,),
        "chorus": (60,),
        "pre-chorus": (70,),
        "bridge": (80,),
        "silence": (90,),
        "outro": (100,),
        "colon": (110,),
    }


def make_guard(target_s=45, mode="base_guard_v7", lyrics="[Chorus]\nhello world\n"):
    g = R8Guard(target_s, mode, lyrics, use_section_guard=True)
    g.header = list(HEADER)
    g.meters = {"Vocal": (4, 4), "Ins": (4, 4)}
    g.active = (4, 4)
    g.tempo = 120
    g.unit = Fraction(1, 8)
    g.Q_total = Fraction(target_s * 120, 60)
    g.W_close = min(32, g.Q_total / 4)
    g.elapsed_q = Fraction(8)
    g.voice = "Ins"
    g.ready = True
    return g


class TestR8(unittest.TestCase):
    def test_guard_v7_short_song_allows_one_interlude_then_bans(self):
        with patch("r8_guard.r5_vocab", mock_vocab), patch("r8_guard.section_bans", return_value=(50, 90)):
            g = make_guard(45, "base_guard_v7", "[Chorus]\nhello\n")
            g.current_section = "chorus"
            g.seen_section = True
            g.ins = 4
            g.partial = "%"
            bans = g.bans()
            # Mid-song intro banned, first interlude ALLOWED on 45s!
            self.assertIn(20, bans)
            self.assertNotIn(30, bans)
            # After entering interlude, consec interlude AND second interlude banned.
            g._consume("% interlude")
            self.assertEqual(g.interlude_count, 1)
            g.partial = "%"
            bans2 = g.bans()
            self.assertIn(20, bans2)
            self.assertIn(30, bans2)

    def test_guard_v7_redirect_and_exit_caps_prevent_ping_pong(self):
        g = make_guard(270, "base_guard_v7", "[Chorus]\nhello\n")
        g.elapsed_q = Fraction(20)
        g.current_section = "chorus"
        g.seen_section = True
        g.consec_sung_rest = 4
        g.vocal = 8
        g.ins = 4
        g.voice = "Ins"
        g.ready = True
        g.interlude_redirects = g._max_redirects()
        out = g._consume("C8 | C8 | C8 | C8 |")
        # Once redirect cap is hit, Rule 2 does NOT emit another section redirect.
        self.assertEqual(out, "")
        # Interlude exit cap check:
        g2 = make_guard(90, "base_guard_v7", "[Chorus]\nhello\n")
        g2.elapsed_q = Fraction(20)
        g2.current_section = "interlude"
        g2.seen_section = True
        g2.section_bars = 4
        g2.vocal = 8
        g2.ins = 4
        g2.voice = "Ins"
        g2.interlude_exits = g2._max_exits()
        self.assertEqual(g2._consume("C8 | C8 | C8 | C8 |"), "")

    def test_nat_clean_never_injects_or_forces_end(self):
        with patch("r8_guard.r5_vocab", mock_vocab), patch("r8_guard.section_bans", return_value=(50, 90)):
            g = make_guard(45, "nat_clean", "[Chorus]\nhello\n")
            g.elapsed_q = g.Q_total - 2
            g.vocal = 4
            g.ins = 0
            g.voice = "Ins"
            self.assertFalse(g.mask_end(10, 4096))
            self.assertFalse(g.force_end())
            self.assertEqual(g._consume("C8 | C8 | C8 | C8 |"), "")
            g._consume("% chorus")
            g.partial = "%"
            self.assertIn(20, g.bans())

    def test_helpers_and_multilingual_syllables(self):
        abc_ok = "% chorus\nV: Vocal\nC4 D4 E4 F4 |\n% interlude\n% chorus\n% outro\n"
        abc_mid_intro = "% chorus\n% intro\n% chorus\n% outro\n"
        abc_consec = "% chorus\n% interlude\n% interlude\n% outro\n"
        self.assertFalse(c8.has_midsong_intro(abc_ok))
        self.assertTrue(c8.has_midsong_intro(abc_mid_intro))
        self.assertFalse(c8.has_consec_interlude(abc_ok))
        self.assertTrue(c8.has_consec_interlude(abc_consec))
        self.assertTrue(c8.missing_sung_sections("[Verse]\na\n[Chorus]\nb\n", abc_ok))
        self.assertFalse(c8.missing_sung_sections("[Chorus]\nb\n", abc_ok))
        self.assertGreaterEqual(c8.est_syllables_multi("你好世界\n안영\nこんにちは"), 9)
        self.assertEqual(c8.est_syllables_multi("hello world"), round(1.35 * 2))

    def test_sample_replay_prefers_natural_end(self):
        cond = [
            {"id": f"nat-{i}", "bucket": 45, "language": "English", "src": "nat_v8", "natural_end": True}
            for i in range(6)
        ] + [
            {"id": f"bo-{i}", "bucket": 45, "language": "English", "src": "bo4_v8", "natural_end": False}
            for i in range(6)
        ]
        rep = b8.sample_replay_natural(cond, 0.25)
        self.assertEqual(len(rep), 4)
        self.assertTrue(all(r["natural_end"] for r in rep))
        self.assertTrue(all(r["replay"] for r in rep))

    def test_passes_v8_rejects_defects(self):
        job = {"kind": "bo4", "target_s": 45, "bucket": 45, "lyrics": "[Chorus]\n你我他\n"}
        base = {
            "abc_valid": True, "truncated": False, "T_abc": 45.0,
            "stripped_abc": "% chorus\n% outro\n",
            "has_midsong_intro": False, "has_consec_interlude": False, "missing_sung_sections": False,
            "meter_switches": 0, "terminal_empty_bars": 0, "silence": 0,
            "section_alignment": 1.0, "motif_repetition": 0.30, "vocal_sung_pct": 0.72,
            "max_consec_sung_rest": 1, "note_syl_ratio": 1.1, "intro_bars": 0, "natural_end": True,
        }
        self.assertTrue(g8.passes_v8(job, base))
        self.assertFalse(g8.passes_v8(job, dict(base, has_midsong_intro=True)))
        self.assertFalse(g8.passes_v8(job, dict(base, has_consec_interlude=True)))
        self.assertFalse(g8.passes_v8(job, dict(base, missing_sung_sections=True)))
        self.assertFalse(g8.passes_v8(job, dict(base, note_syl_ratio=0.4)))

    def test_annotate_r8_natural_end_weighting(self):
        import numpy as np
        fake_ids = np.array([1, 2, 3], dtype=np.int64)
        fake_w = np.array([1.0, 2.0, 4.0], dtype=np.float32)
        fake_t = np.array([0, 1, 3], dtype=np.uint8)
        fake_kl = np.array([True, False, False], dtype=np.bool_)
        row_nat = {"replay": False, "end_reason": "sampled_abc_end", "outro_source": "natural"}
        row_inj = {"replay": False, "end_reason": "aligned_abc_end", "outro_source": "injected"}
        with patch("r8_train_lora.annotate_r7", return_value=(fake_ids, fake_w.copy(), fake_t, fake_kl)):
            _, w1, _, _ = annotate_r8(row_nat, (1.0, 2.5, 4.0, 6.0), 0.0, 1.35)
            _, w2, _, _ = annotate_r8(row_inj, (1.0, 2.5, 4.0, 6.0), 0.0, 1.35)
            _, w3, _, _ = annotate_r8(row_nat, (1.0, 2.5, 4.0, 6.0), 0.0, 1.35, replay=True)
        self.assertTrue(np.allclose(w1, fake_w * 1.35))
        self.assertTrue(np.allclose(w2, fake_w))
        self.assertTrue(np.allclose(w3, fake_w))


if __name__ == "__main__":
    unittest.main()
