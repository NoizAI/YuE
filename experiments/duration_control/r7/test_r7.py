"""Offline unit tests for R7 unclocked ultra-gold pipeline."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import r7_build_data as build_data
import r7_common as common
import r7_eval_run as evaluate
import r7_pipeline as pipeline
import r7_train_lora as train


class CharTokenizer:
    def encode(self, text):
        return list(map(ord, text))

    def decode(self, ids):
        return "".join(map(chr, ids))


TOK = CharTokenizer()
ABC = (
    'X:1\nT:\nM:4/4\nL:1/16\nQ:1/4=120\n'
    'V: Vocal clef=treble name="Vocal Melody" snm="Vocal"\n'
    'V: Ins clef=treble name="Ins Melody" snm="Inst."\nK:C\n'
    '% verse\nV: Vocal\n"C"C16|\nV: Ins\nC16|\n'
    '% outro\nV: Vocal\n"C"C16|\nV: Ins\nC16|\n'
)


def make_row(sid, bucket=75, abc=ABC, pool=1, lyrics=None):
    return dict(
        id=f"src-{sid}", source_id=str(sid), language="English", genre="pop", seed=123,
        style="pop, singing", lyrics=lyrics or f"[Verse]\nline {sid} alpha\n[Outro]\nline {sid} beta",
        n_lines=2, pool=pool, replay=False, bucket=bucket, target_s=bucket,
        T_abc=float(bucket), stripped_abc=abc, abc_valid=True, truncated=False,
        silence=0, meter_switches=0, terminal_empty_bars=0,
    )


class R7Tests(unittest.TestCase):
    def test_annotate_r7_tempo_sections_outro_end(self):
        p = make_row("1")
        weights = train.parse_weights(train.DEFAULT_WEIGHTS)
        with patch.object(train, "tokenizer", return_value=TOK):
            ids, w, types, kl = train.annotate_r7(p, weights, replay=False)
            r_ids, r_w, r_types, r_kl = train.annotate_r7(dict(p, replay=True), weights, replay_ce_weight=0.35)
        text = "".join(chr(t) if 0 <= t < 128 else "?" for t in ids.tolist())
        self.assertIn("[Duration]", text)
        self.assertNotIn("[budget:", text)
        self.assertNotIn("[left=", text)
        # Q: tempo line -> type=1, kl=0
        q_idx = text.index("Q:1/4=120")
        self.assertTrue(np.all(types[q_idx:q_idx + 9] == 1))
        self.assertTrue(np.all(~kl[q_idx:q_idx + 9]))
        # % verse -> type=1, kl=0
        v_idx = text.index("% verse")
        self.assertTrue(np.all(types[v_idx:v_idx + 7] == 1))
        self.assertTrue(np.all(~kl[v_idx:v_idx + 7]))
        # % outro -> type=2, kl=0
        o_idx = text.index("% outro")
        self.assertTrue(np.all(types[o_idx:o_idx + 7] == 2))
        self.assertTrue(np.all(~kl[o_idx:o_idx + 7]))
        # ABC_END -> type=3, kl=0
        self.assertEqual(int(types[-1]), 3)
        self.assertFalse(bool(kl[-1]))
        self.assertAlmostEqual(float(w[-1]), 6.0)
        # Music notes keep type=0, kl=1, weight=1.0
        n_idx = text.index('"C"C16|')
        self.assertTrue(np.all(types[n_idx:n_idx + 7] == 0))
        self.assertTrue(np.all(kl[n_idx:n_idx + 7]))
        self.assertTrue(np.allclose(w[n_idx:n_idx + 7], 1.0))
        self.assertFalse(np.any(kl & (types != 0)))
        # Replay has no [Duration] and all ABC tokens have type=0, kl=1
        r_text = "".join(chr(t) if 0 <= t < 128 else "?" for t in r_ids.tolist())
        self.assertNotIn("[Duration]", r_text)
        self.assertTrue(np.all(r_types == 0))
        self.assertTrue(np.all(r_kl[r_w > 0]))
        self.assertTrue(np.allclose(r_w[r_w > 0], 0.35))

    def test_epoch_rank_prefers_clean_t3_over_undertrained_ep1(self):
        ep1_t3 = dict(n_valid=24, within_5s_all=1.0, motif_repetition=0.631, vocal_sung_pct=0.629, max_consec_sung_rest=4)
        ep1_t1 = dict(within_10pct_all=0.292, MAE_s=35.2)
        ep3_t3 = dict(n_valid=24, within_5s_all=1.0, motif_repetition=0.450, vocal_sung_pct=0.710, max_consec_sung_rest=2)
        ep3_t1 = dict(within_10pct_all=0.450, MAE_s=22.0)
        self.assertGreater(evaluate.epoch_rank(ep3_t3, ep3_t1), evaluate.epoch_rank(ep1_t3, ep1_t1))
        bad_t3 = dict(n_valid=22, within_5s_all=0.917, motif_repetition=0.20, vocal_sung_pct=0.80, max_consec_sung_rest=1)
        self.assertGreater(evaluate.epoch_rank(ep1_t3, ep1_t1), evaluate.epoch_rank(bad_t3, ep3_t1))

    def test_pipeline_configs(self):
        self.assertEqual(list(pipeline.ARMS), ["R7-A", "R7-B", "R7-C", "R7-D"])
        for i, arm in enumerate(pipeline.ARMS):
            self.assertEqual(pipeline.ARMS[arm]["gpu"], i)
            tcmd, ecmd = pipeline.commands(arm)
            targs = train.parse_args(tcmd[2:])
            self.assertEqual(targs.start_layer, 0)
            self.assertEqual(targs.epochs, 4)
            self.assertEqual(evaluate.parse_args(ecmd[2:]).run_dir, targs.out_dir)

    def test_build_data_dedup_and_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cm, bo, out = root / "cm", root / "bo", root / "out"
            cm.mkdir(); bo.mkdir()
            prompts = root / "prompts.json"
            common.save(prompts, [make_row("heldout")])
            common.write_rows(cm / "val.jsonl", [make_row("valrow")])
            common.write_rows(cm / "train.jsonl", [
                make_row("1", 75, pool=1),
                make_row("2", 105, pool=2),
                make_row("3", 45, pool=1),
                make_row("4", 150, pool=1),
                make_row("valrow", 75, pool=1),
                make_row("heldout", 75, pool=1),
                make_row("badclk", 75, abc=ABC.replace("% verse", "% [left=40q] verse")),
            ])
            common.write_rows(bo / "train.jsonl", [
                make_row("1", 75, pool=1),  # duplicate -> cm_p1 wins
                make_row("5", 210, pool=1),
            ])
            with patch.object(build_data, "audit", return_value=dict(motif_repetition=0.25, section_alignment=1.0)), \
                 patch.object(build_data, "vocal_quality", return_value=dict(max_consec_sung_rest=1)):
                summary = build_data.build(cm, bo, out, prompts, replay_ratio=0.25)
            self.assertTrue(summary["zero_leakage"])
            self.assertEqual(summary["identity_overlap"], 0)
            self.assertEqual(summary["cond"], 5)
            self.assertEqual(summary["src_mix"], {"cm_p1": 3, "bo6": 1, "cm_p2": 1})
            self.assertEqual(summary["replay"], round(5 * 0.25 / 0.75))
            self.assertEqual(summary["train"], summary["cond"] + summary["replay"])

    def test_midsong_intro_ban_and_bo_score_v2(self):
        import r5_guard
        import r7_eval_v6 as v6

        fake_vocab = {"intro": (101, 102), "interlude": (201, 202), "meter": (301,), "tie": (401,)}
        with patch.object(r5_guard, "r5_vocab", return_value=fake_vocab), \
             patch.object(r5_guard, "section_bans", return_value=(999,)):
            g = r5_guard.R5ClockGuard(45, "base_guard_v5", "[Chorus]\nhi\n[Outro]\nbye")
            for line in (
                "X:1\n", "T:\n", "M:4/4\n", "L:1/16\n", "Q:1/4=120\n",
                'V: Vocal clef=treble name="Vocal Melody" snm="Vocal"\n',
                'V: Ins clef=treble name="Ins Melody" snm="Inst."\n',
                "K:C\n",
            ):
                g.feed(line)
            self.assertFalse(g.seen_section)
            g.partial = "%"
            # Before any section or bars, intro is allowed; short-song interlude is banned.
            bans_before = set(g.bans())
            self.assertNotIn(101, bans_before)
            self.assertTrue({201, 202}.issubset(bans_before))
            g.partial = ""
            g.feed("% chorus\n")
            self.assertTrue(g.seen_section)
            g.partial = "%"
            bans_after = set(g.bans())
            self.assertTrue({101, 102}.issubset(bans_after))
            # Long song with [Interlude]: mid-song intro banned, interlude NOT banned.
            gl = r5_guard.R5ClockGuard(150, "base_guard_v5", "[Verse]\nhi\n[Interlude]\n[Outro]\nbye")
            gl.header = ["X:1"] * 8
            gl.W_close = 32
            gl.seen_section = True
            gl.partial = "%"
            bans_long = set(gl.bans())
            self.assertTrue({101, 102}.issubset(bans_long))
            self.assertNotIn(201, bans_long)

        # Test bo_score_v2 catches mid-song intro & sparse notes vs clean chorus score.
        prompt = dict(target_s=45, language="Mandarin", lyrics="[Chorus]\n我还爱你眼泪变得甜蜜\n[Outro]\n说爱你")
        bad_loop_abc = (
            'X:1\nT:\nM:4/4\nL:1/16\nQ:1/4=133\nK:A\n'
            '% chorus\nV: Vocal\n"A"c4d4e4f4|\nV: Ins\nZ|\n'
            '% intro\nV: Vocal\n"A"c4d4e4f4|\nV: Ins\nZ|\n'
        )
        sparse_abc = (
            'X:1\nT:\nM:4/4\nL:1/16\nQ:1/4=133\nK:A\n'
            '% chorus\nV: Vocal\n"A"c4z12|\nV: Ins\nZ|\n'
        )
        clean_abc = (
            'X:1\nT:\nM:4/4\nL:1/16\nQ:1/4=133\nK:A\n'
            '% chorus\nV: Vocal\n"A"c2d2e2f2g2a2b2c2|\nV: Ins\nZ|\n'
            '% outro\nV: Vocal\n"A"c2d2e2f2z8|\nV: Ins\nZ|\n'
        )
        self.assertTrue(v6.has_midsong_intro(bad_loop_abc))
        self.assertFalse(v6.has_midsong_intro(clean_abc))
        self.assertEqual(v6.vocal_note_count(clean_abc), 12)
        base = dict(abc_valid=True, truncated=False, T_abc=45.0, motif_repetition=0.30,
                    vocal_sung_pct=0.70, max_consec_sung_rest=1, seen_outro=True,
                    section_alignment=1.0, mean_base_nll=0.2)
        s_clean = v6.bo_score_v2(prompt, dict(base, stripped_abc=clean_abc))
        s_loop = v6.bo_score_v2(prompt, dict(base, stripped_abc=bad_loop_abc, motif_repetition=0.68))
        s_sparse = v6.bo_score_v2(prompt, dict(base, stripped_abc=sparse_abc))
        self.assertLess(s_clean, s_sparse)
        self.assertLess(s_sparse, s_loop)


if __name__ == "__main__":
    unittest.main()
