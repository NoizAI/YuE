"""Offline unit tests for R9 aesthetic/fidelity helpers, Bo4 scorer, passes_v9, and build gates."""
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import r9_common as c9  # noqa: E402
import r9_gen_data as g9  # noqa: E402
import r9_build_data as b9  # noqa: E402


class TestR9(unittest.TestCase):
    def test_meter_and_bpm_matching(self):
        abc_44_120 = "X:1\nM:4/4\nQ:1/4=120\nK:C\n"
        abc_24_120 = "X:1\nM:2/4\nQ:1/4=120\nK:C\n"
        abc_68_93 = "X:1\nM:6/8\nQ:1/4=93\nK:Dm\n"
        abc_44_118 = "X:1\nM:4/4\nQ:1/4=118\nK:G\n"
        self.assertTrue(c9.meter_matches("English, Pop, 120 BPM, 4/4", abc_44_120))
        self.assertFalse(c9.meter_matches("English, Pop, 120 BPM, 4/4", abc_24_120))
        self.assertTrue(c9.meter_matches("English, chamber folk waltz, 99 BPM, 3/4", abc_68_93))
        self.assertTrue(c9.bpm_matches("English, Pop, 63 BPM, 4/4", abc_44_120))   # 2x half-time allowed
        self.assertFalse(c9.bpm_matches("English, Pop, 78 BPM, 4/4", abc_44_118))  # 118 != 78/156

    def test_is_clean_modern_qq(self):
        self.assertFalse(c9.is_clean_modern_qq({"genre": "classical opera", "style": "Mandarin, opera", "language": "Mandarin", "lyrics": "你好世界"}))
        self.assertFalse(c9.is_clean_modern_qq({"genre": "pop", "style": "Japanese, pop", "language": "Japanese", "lyrics": "몸은 떨어져있어도"}))
        self.assertFalse(c9.is_clean_modern_qq({"genre": "pop", "style": "Japanese, pop", "language": "Japanese", "lyrics": "船が一隻 げà虼颏"}))
        self.assertFalse(c9.is_clean_modern_qq({"genre": "pop", "style": "English, pop", "language": "English", "lyrics": "Intro\nhello world"}))
        self.assertTrue(c9.is_clean_modern_qq({"genre": "indie pop", "style": "English, indie pop, 112 BPM, 4/4", "language": "English", "lyrics": "[Verse]\nhello midnight lights"}))

    def test_aesthetic_bo_score_prefers_hook_and_right_meter(self):
        p = {"target_s": 75, "style": "English, Pop, 78 BPM, 4/4", "lyrics": "[Chorus]\nhello world\n"}
        good_hook = {
            "abc_valid": True, "truncated": False, "T_abc": 75.0,
            "stripped_abc": "M:4/4\nQ:1/4=78\n% chorus\n% outro\n",
            "motif_repetition": 0.48, "vocal_sung_pct": 0.70, "max_consec_sung_rest": 1,
            "mean_base_nll": 0.18, "seen_outro": True, "end_reason": "sampled_abc_end", "outro_source": "natural",
        }
        wrong_meter_square = {
            **good_hook,
            "stripped_abc": "M:2/4\nQ:1/4=118\n% chorus\n% outro\n",
            "motif_repetition": 0.25, "mean_base_nll": 0.25,
        }
        self.assertLess(c9.aesthetic_bo_score_v9(p, good_hook), c9.aesthetic_bo_score_v9(p, wrong_meter_square))

    def test_passes_v9_fidelity_gates(self):
        job = {"kind": "bo4", "target_s": 75, "bucket": 75, "style": "English, Pop, 78 BPM, 4/4", "lyrics": "[Chorus]\nhello\n"}
        base = {
            "abc_valid": True, "truncated": False, "T_abc": 75.0,
            "stripped_abc": "M:4/4\nQ:1/4=78\n% chorus\n% outro\n",
            "has_midsong_intro": False, "has_consec_interlude": False, "missing_sung_sections": False,
            "meter_match": True, "bpm_match": True,
            "meter_switches": 0, "terminal_empty_bars": 0, "silence": 0,
            "section_alignment": 1.0, "motif_repetition": 0.50, "vocal_sung_pct": 0.65,
            "max_consec_sung_rest": 2, "note_syl_ratio": 1.0, "intro_bars": 2, "natural_end": True,
        }
        self.assertTrue(g9.passes_v9(job, base))
        self.assertFalse(g9.passes_v9(job, dict(base, meter_match=False)))
        self.assertFalse(g9.passes_v9(job, dict(base, bpm_match=False)))
        self.assertFalse(g9.passes_v9(job, dict(base, has_midsong_intro=True)))
        # Healthy pop hook (0.50) passes!
        self.assertTrue(g9.passes_v9(job, dict(base, motif_repetition=0.58)))
        self.assertFalse(g9.passes_v9(job, dict(base, motif_repetition=0.68)))

    def test_sample_replay_modern_natural_prefers_modern(self):
        cond = [
            {"id": f"m-{i}", "bucket": 45, "language": "Mandarin", "src": "modern_nat", "natural_end": True}
            for i in range(4)
        ] + [
            {"id": f"q-{i}", "bucket": 45, "language": "Mandarin", "src": "qq_nat_clean", "natural_end": True}
            for i in range(4)
        ] + [
            {"id": f"b-{i}", "bucket": 45, "language": "Mandarin", "src": "modern_bo4", "natural_end": False}
            for i in range(4)
        ]
        rep = b9.sample_replay_modern_natural(cond, 0.25)
        self.assertEqual(len(rep), 4)
        self.assertTrue(all(r["natural_end"] for r in rep))
        self.assertTrue(all(r["src"] == "modern_nat" for r in rep))


if __name__ == "__main__":
    unittest.main()
