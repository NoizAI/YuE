"""Offline Stage C+D tests. No checkpoint, GPU, network or training process is required."""
import io
import json
import sys
import tempfile
import unittest
from contextlib import nullcontext, redirect_stderr
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import r5_common as common
import r5_decode as decode
import r5_eval_run as evaluate
import r5_gen_data as gen
import r5_guard as guard
import r5_train_eval_pipeline as pipeline


HEADER = "X:1\nT:T\nM:4/4\nL:1/16\nQ:1/4=120\nV: Vocal\nV: Ins\nK:C\n"
VOCAL = "% verse\nV: Vocal\n"


class GuardTests(unittest.TestCase):
    def setUp(self):
        meter = ["M", " M", "M:", "M:4/4", "\t M:3/4", "More"]
        intro = ["intro", "Intro", " intro", " Intro", "INTRO", " INTRO"]
        interlude = [
            "interlude", "Interlude", " interlude", " Interlude", "INTERLUDE", " INTERLUDE",
            "instrumental", "Instrumental", " instrumental", " Instrumental", "INSTRUMENTAL", " INSTRUMENTAL",
        ]
        tie = ["-", "-|", "g2-|"]
        valid = list("ABCDEFGabcdefgmzZ|") + ['"Cm"', ' "C/G"z16', " z", " a", ":","\nM"]
        pieces = meter + intro + interlude + tie + valid
        tok = SimpleNamespace(_enc=SimpleNamespace(n_vocab=len(pieces)),
                              decode=lambda ids: pieces[ids[0]],
                              encode=lambda s: [pieces.index(s)])
        self.meter = tuple(range(len(meter)))
        off = len(meter)
        self.intro = tuple(range(off, off + len(intro)))
        off += len(intro)
        self.interlude = tuple(range(off, off + len(interlude)))
        off += len(interlude)
        self.tie = tuple(range(off, off + len(tie)))
        guard.r5_vocab.cache_clear()
        self.addCleanup(guard.r5_vocab.cache_clear)
        with patch.object(guard, "tokenizer", return_value=tok), \
                patch.object(guard, "r4_vocab", return_value={"meter": (2,), "outro": (88,)}):
            vocab = guard.r5_vocab()
        self.assertEqual(vocab["meter"], self.meter)
        self.assertEqual(vocab["intro"], self.intro)
        self.assertEqual(vocab["interlude"], self.interlude)
        self.assertTrue(set(self.intro).isdisjoint(self.interlude))
        self.assertEqual(vocab["tie"], self.tie)

    def test_mask_and_real_parse_error(self):
        import numpy as np
        for mode in ("base_guard_v4", "r5_guard_v1"):
            g = guard.R5ClockGuard(75, mode, "[Verse]")
            self.assertEqual(bool(g.feed(HEADER)), mode == "r5_guard_v1")
            g.feed(VOCAL)
            self.assertEqual(g.bans(), self.meter)
            scores = np.zeros((1, evaluate.dp.ABC_END + 1))
            g.mask(scores, 31, 4096)
            self.assertEqual(np.where(np.isneginf(scores[0]))[0].tolist(), [*self.meter, evaluate.dp.ABC_END])
            g.feed("M\n")
            self.assertIn("final barline", g.error)
            self.assertFalse(g.mask_end(32, 4096))
            self.assertFalse(g.force_end())
            self.assertEqual(g.bans(), ())
            scores.fill(0)
            g.mask(scores, 32, 4096)
            self.assertTrue(np.isfinite(scores).all())
            g.sampled_end(32, 4096)
            self.assertEqual(g.end_reason, "error_release")

    def test_decode_mode_contracts(self):
        import numpy as np
        fake_torch = SimpleNamespace(
            inference_mode=nullcontext, Generator=lambda **kw: SimpleNamespace(manual_seed=lambda seed: seed),
            stack=lambda draws: np.array(draws))
        graph = SimpleNamespace(prefill=lambda: np.zeros((1, decode.dp.ABC_END+1)), close=lambda: None)
        ar = SimpleNamespace(GraphAR=lambda *a, **kw: graph, BatchGraphAR=None)
        embed = SimpleNamespace(weight=SimpleNamespace(device="cuda"))
        model = SimpleNamespace(config=SimpleNamespace(vocab_size=1), model=SimpleNamespace(embed_tokens=embed))
        prompt = dict(seed=3, target_s=75, lyrics="[Verse]")
        tok = SimpleNamespace(decode=lambda ids: "")
        with patch.dict(sys.modules, {"torch": fake_torch, "yue2.batching": ar, "yue2.cuda_graph": ar}), \
                patch.multiple(decode, tokenizer=lambda: tok, prompt_ids=lambda p, t, clocked: [clocked],
                               make_abc_allowed_mask=lambda *a: None, fast_sample_abc=lambda *a: decode.dp.ABC_END,
                               describe=lambda *a, **kw: dict(kw, abc_valid=False)), \
                patch.object(decode.dp, "admit", return_value=(1, {})) as admit:
            for mode in ("clock_only", "r5_guard_v1", "r5_guard_v2", "base_guard_v2", "base_guard_v4", "base_guard_v5"):
                result = decode.symbolic_batch(model, [prompt], mode, None, use_section_guard=False)
                clocked = mode in ("clock_only", "r5_guard_v1", "r5_guard_v2")
                self.assertEqual(result[0]["mode"], mode)
                admit.assert_called_with(model, [[clocked]], decode.dp.ABC.max_tokens + (6144 if clocked else 256))

    def test_tail_and_sections(self):
        g = guard.R5ClockGuard(75, "r5_guard_v1", "[Verse]")
        g.feed(HEADER)
        g.feed("%")
        with patch.object(guard, "section_bans", return_value=(77,)) as bans:
            self.assertEqual(g.bans(), (77,))
            bans.assert_called_once_with(("bridge", "chorus", "pre-chorus"), True)
        g.feed(" verse\nV: Vocal\n")
        self.assertTrue(g.mask_end(3967, 4096))
        self.assertTrue(g.bans())
        self.assertFalse(g.mask_end(3968, 4096))
        self.assertFalse(g.bans())
        g.sampled_end(3968, 4096)
        self.assertEqual(g.end_reason, "safety_valve")
        g.ready, g.elapsed_q = True, g.Q_total
        self.assertTrue(g.force_end())
        g.sampled_end(3969, 4096)
        self.assertEqual(g.end_reason, "sampled_abc_end")
        g.error = "invalid"
        self.assertFalse(g.force_end())
        g = guard.R5ClockGuard(75, "clock_only", "[Verse]", use_section_guard=False)
        self.assertFalse(g.forbidden)
        self.assertFalse(g.mask_end(4, 4096))
        self.assertFalse(g.guarded)
        self.assertTrue(g.clocked)

    def test_guard_v2_intro_cap_and_interlude_redirect(self):
        # 1. target_s=45 allows intro, bans interlude (without [Interlude]), and caps intro cleanly
        for mode, expect_prefix in (("r5_guard_v2", "% [left="), ("base_guard_v5", "% chorus\n")):
            g45 = guard.R5ClockGuard(45, mode, "[Chorus]\nHello")
            g45.feed(HEADER)
            g45.feed("%")
            with patch.object(guard, "section_bans", return_value=(77,)):
                bans = g45.bans()
            self.assertIn(77, bans)
            for i in self.intro:
                self.assertNotIn(i, bans)
            for il in self.interlude:
                self.assertIn(il, bans)
            g45.feed(" intro\n")
            self.assertEqual(g45.feed('V: Vocal\n"C"z16|\nV: Ins\nZ1|\n'), "")
            self.assertEqual(g45.intro_redirects, 0)
            out45 = g45.feed('V: Vocal\n"C"z16|\nV: Ins\nZ1|\n')
            self.assertTrue(out45.startswith(expect_prefix), (mode, out45))
            self.assertIn("chorus", out45)
            self.assertEqual(g45.intro_redirects, 1)
            self.assertEqual(g45.current_section, "chorus")

        # 1a. target_s=45 WITH [Interlude] and target_s=75 do NOT ban interlude
        for tgt, lyr in ((45, "[Chorus]\nHi\n[Interlude]\n[Chorus]\nBye"), (75, "[Chorus]\nHello")):
            ga = guard.R5ClockGuard(tgt, "r5_guard_v2", lyr)
            ga.feed(HEADER)
            ga.feed("%")
            with patch.object(guard, "section_bans", return_value=(77,)):
                bans = ga.bans()
            self.assertEqual(bans, (77,))
            for il in self.interlude:
                self.assertNotIn(il, bans)

        # 1b. Rule 2 on target_s=45 without [Interlude] redirects sung rest to resume_sung (chorus), not interlude
        g45r = guard.R5ClockGuard(45, "r5_guard_v2", "[Verse]\nA\n\n[Chorus]\nB")
        g45r.feed(HEADER)  # 45s @ 120 BPM = 90q, W_close=22.5
        g45r.feed("% verse\n")
        g45r.feed('V: Vocal\n"C"c4d4e4f4|"C"z16|"C"z16|"C"z16|\nV: Ins\n')
        # (b) Boundary tie ban triggers on final bar of Ins when consec_sung_rest >= 3
        g45r.feed("e16|e16|e16|")
        for t in self.tie:
            self.assertIn(t, g45r.bans())
        out45r = g45r.feed("e16|\n")
        self.assertEqual(out45r, "% [left=74q] chorus\n")
        self.assertEqual(g45r.interlude_redirects, 1)
        self.assertEqual(g45r.current_section, "chorus")

        # 1c. Final-bar tie ban on (a) 4-bar intro block, (c) closing/end window, & open tie accumulation
        g_tie = guard.R5ClockGuard(45, "r5_guard_v2", "[Chorus]\nHello")
        g_tie.feed(HEADER)
        g_tie.feed("% intro\n")
        g_tie.feed('V: Vocal\nZ|"C"z16|"Am"z16|"F"z16|\nV: Ins\n')
        for partial in ("", "e16|", "e16|"):
            self.assertEqual(g_tie.feed(partial), "")
            for t in self.tie:
                self.assertNotIn(t, g_tie.bans())
        self.assertEqual(g_tie.feed("e16|"), "")
        for t in self.tie:
            self.assertIn(t, g_tie.bans())
        # (c) Near closing / end window (next_R <= max(8, W_close / 2))
        g_close = guard.R5ClockGuard(45, "r5_guard_v2", "[Chorus]\nHello")
        g_close.feed(HEADER)  # Q_total=90, W_close=22.5 -> threshold 11.25
        g_close.feed("% chorus\n")
        g_close.elapsed_q = 76
        g_close.vocal = g_close.ins = 19
        g_close.feed('V: Vocal\n"C"c16|\nV: Ins\n')  # needed=1 -> next_R=10 <= 11.25
        for t in self.tie:
            self.assertIn(t, g_close.bans())
        # Even if an open tie slips through (ready=False), section_bars must still accumulate.
        g_open = guard.R5ClockGuard(45, "r5_guard_v2", "[Chorus]\nHello")
        g_open.feed(HEADER)
        g_open.feed("% intro\n")
        self.assertEqual(g_open.feed('V: Vocal\nZ|"C"z16|"Am"z16|"F"z16|\nV: Ins\ne16|e16|e16|e16-|\n'), "")
        self.assertFalse(g_open.ready)
        self.assertEqual(g_open.section_bars, 4)
        self.assertEqual(g_open.intro_redirects, 0)

        # 2. target_s=75 redirects intro after 4 bars to first sung section
        for mode, expect_prefix in (("r5_guard_v2", "% [left="), ("base_guard_v5", "% chorus\n")):
            g75 = guard.R5ClockGuard(75, mode, "[Chorus]\nHello")
            g75.feed(HEADER)
            g75.feed("% intro\n")
            out = g75.feed('V: Vocal\n"C"z16|"C"z16|"C"z16|"C"z16|\nV: Ins\nZ4|\n')
            self.assertTrue(out.startswith(expect_prefix), (mode, out))
            self.assertIn("chorus", out)
            self.assertEqual(g75.intro_redirects, 1)
            self.assertEqual(g75.current_section, "chorus")

        # 3. 3+ consecutive sung rest bars redirect to % interlude, then 8-bar interlude exits to chorus
        g150 = guard.R5ClockGuard(150, "r5_guard_v2", "[Verse]\nA\n\n[Chorus]\nB")
        g150.feed(HEADER)  # 150s @ 120 BPM = 300q
        g150.feed("% verse\n")
        self.assertEqual(g150.feed('V: Vocal\n"C"c4d4e4f4|"C"z16|"C"z16|"C"z16|\nV: Ins\nZ4|\n'),
                         "% [left=284q] interlude\n")
        self.assertEqual(g150.interlude_redirects, 1)
        out_exit = g150.feed('V: Vocal\nZ4|\nV: Ins\nZ4|\nV: Vocal\nZ4|\nV: Ins\nZ4|\n')
        self.assertEqual(out_exit, "% [left=252q] chorus\n")
        self.assertEqual(g150.interlude_exits, 1)

        # 4. Near budget end (0 < R <= W_close), sung rest redirects to % outro
        g_end = guard.R5ClockGuard(60, "base_guard_v5", "[Chorus]\nHi")
        g_end.feed(HEADER)  # Q_total=120, W_close=30
        g_end.feed("% chorus\n")
        g_end.feed('V: Vocal\nZ4|\nV: Ins\nZ4|\n')  # R=104
        g_end.elapsed_q = 96
        g_end.vocal = g_end.ins = 24
        out_o = g_end.feed('V: Vocal\nZ4|\nV: Ins\nZ4|\n')  # R=8 <= W_close
        self.assertEqual(out_o, "% outro\n")
        self.assertEqual(g_end.outro_source, "injected")

        # 5. base_guard_v5: vocal tie ban when R<=16, early 1-block outro, suppress late outro & force_end at R<=4
        gk = guard.R5ClockGuard(60, "base_guard_v5", "[Chorus]\nHi")
        gk.feed(HEADER)  # Q_total=120
        gk.feed("% chorus\nV: Vocal\n")
        for t_id in self.tie:
            self.assertNotIn(t_id, gk.bans())
        gk.elapsed_q = 104  # R=16 -> vocal tie banned
        gk.vocal = gk.ins = 26
        for t_id in self.tie:
            self.assertIn(t_id, gk.bans())
        # Early 1-block outro injection when 4 < R <= 16
        ge = guard.R5ClockGuard(60, "base_guard_v5", "[Chorus]\nHi")
        ge.feed(HEADER)  # Q_total=120, 4/4 block_q_est=16
        ge.feed("% chorus\n")
        ge.elapsed_q = 92
        ge.vocal = ge.ins = 23
        self.assertEqual(ge.feed('V: Vocal\n"C"c16|"C"c16|"C"c16|"C"c16|\nV: Ins\nZ4|\n'), "% outro\n")  # R=12
        self.assertEqual(ge.outro_source, "injected")
        # Suppress late % outro when R <= 4 and force_end at R <= 4
        gl = guard.R5ClockGuard(60, "base_guard_v5", "[Chorus]\nHi")
        gl.feed(HEADER)  # Q_total=120
        gl.feed("% chorus\n")
        gl.elapsed_q = 100
        gl.vocal = gl.ins = 25
        self.assertEqual(gl.feed('V: Vocal\n"C"c16|"C"c16|"C"c16|"C"c16|\nV: Ins\nZ4|\n'), "")  # R=4
        self.assertIsNone(gl.outro_source)
        self.assertTrue(gl.ready)
        self.assertTrue(gl.force_end())


class DataTests(unittest.TestCase):
    def test_vocal_quality(self):
        abc = ('% intro\nV: Vocal\nZ4|\nV: Ins\nZ4|\n% verse\nV: Vocal\nM:4/4\nK:G\n'
               '"C/G"z16|"C/G"z16|"C/G"c4d4e4f4|Z2|\nV: Ins\nZ4|\nV: Vocal\nx16|G16|\n')
        quality = gen.vocal_quality(abc)
        self.assertEqual(quality, dict(motif_repetition=6/11, max_consec_sung_rest=3))
        prior = evaluate.audit(dict(lyrics="[Verse]"), dict(abc_valid=True, bars=11, stripped_abc=abc))
        self.assertEqual(quality["motif_repetition"], prior["motif_repetition"])
        for section in ("pre-chorus", "chorus", "bridge", "verse"):
            self.assertEqual(gen.vocal_quality(f'% {section}\nV: Vocal\n"G"X8-|Z4|"A"b1|')[
                "max_consec_sung_rest"], 5)
        self.assertEqual(gen.vocal_quality(""), dict(motif_repetition=None, max_consec_sung_rest=0))

    def test_merge_and_freeze(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            parents = [dict(id=f"p{i}", source_id=str(i), artists=[f"a{i}"], lyrics=f"song {i}",
                            style="folk", pool=1, replay=False, zero_prefix=True, roundtrip=True,
                            bucket="45", language=" English ", stripped_abc=VOCAL + "C16|D16|")
                       for i in range(9)]
            parents[1]["artists"] = parents[0]["artists"]
            parents[-1]["language"] = "invalid"
            children = [dict(p, id=p["id"] + d, parent=p["id"], pool=2, direction=d)
                        for p in [*parents[:3], parents[-1]] for d in ("compressed", "stretched")]
            children[1]["stripped_abc"] = VOCAL + '"C/G"z16|'*4
            children[3]["stripped_abc"] = VOCAL + "x16|z16|X16|"
            common.write_rows(root / "pool1.jsonl", parents)
            common.write_rows(root / "pool2.jsonl", children)
            frozen = root / "existing.jsonl"
            common.write_rows(frozen, [children[0], parents[0], parents[1], children[2]])
            with patch.object(gen, "shard_dir", return_value=root), \
                    patch.object(gen, "exclusions", return_value=(set(), set(), set())):
                mix = root / "mix"
                stats = gen.merge_split(1, out_dir=mix, pool2_max_mrep=.5, pool2_max_sung_rest=2,
                                        val_ids_file=frozen)
                self.assertEqual([stats[k] for k in ("pool1_kept", "pool2_raw", "pool2_kept",
                    "pool2_dropped_direction", "pool2_dropped_mrep", "pool2_dropped_sung_rest",
                    "bad_lang_dropped", "train", "val", "replay")], [8, 6, 4, 0, 1, 1, 1, 11, 4, 3])
                self.assertEqual(stats["pool2_mean_mrep_before"], .75/6)
                self.assertEqual(stats["pool1_mean_mrep"], 0)
                self.assertEqual(stats["pool2_mean_mrep_after"], 0)
                self.assertEqual(common.read(mix / "data_summary.json")["identity_overlap"], 0)
                pool1 = root / "pool1"
                stats = gen.merge_split(1, out_dir=pool1, pool1_only=True, val_ids_file=mix/"val.jsonl")
                self.assertEqual(stats["pool2_kept"], 0)
                self.assertEqual(stats["pool2_dropped_direction"], 6)
                self.assertEqual((pool1/"val.jsonl").read_bytes(), frozen.read_bytes())
                self.assertTrue(all(r["pool"] == 1 and r["source_id"] not in ("0", "1", "8")
                                    for r in common.rows(pool1/"train.jsonl")))
                common.write_rows(frozen, [parents[0]])
                stats = gen.merge_split(1, out_dir=root/"one", pool2_directions="compressed",
                                        val_ids_file=frozen)
                self.assertEqual(stats["pool2_dropped_direction"], 3)
                self.assertFalse(any(r["source_id"] == "1" for r in common.rows(root/"one/train.jsonl")))
                for selector in ({"source_id": 0}, {"id": "p0"}, {"parent": "p0"}):
                    common.write_rows(frozen, [selector])
                    selected = gen.merge_split(1, out_dir=root/"select", pool1_only=True, val_ids_file=frozen)
                    self.assertEqual(selected["val"], 2)
                    self.assertEqual({r["id"] for r in common.rows(root/"select/val.jsonl")}, {"p0", "p1"})
                common.write_rows(root / "pool2.jsonl", children[1:])
                with self.assertRaises(AssertionError):
                    gen.merge_split(1, out_dir=root/"bad", pool1_only=True, val_ids_file=frozen)


class EvalTests(unittest.TestCase):
    def test_hallucinations_and_groups(self):
        clean = evaluate.clean_hallucinations
        text = "作词 李宗盛 作曲李宗盛 词曲 李宗盛 你好 Zither Harp"
        self.assertEqual(clean(text), "你好")
        self.assertEqual(clean("a Zither Harp song").split(), ["a", "song"])
        self.assertEqual(clean("李宗盛"), "李宗盛")
        p = dict(id="149073-45", lyrics="[Verse]\n你好", group="rich_ood")
        raw = evaluate.lyric_score(p, text, "zh")
        self.assertGreater(raw["rate"], 0)
        self.assertEqual(evaluate.lyric_score(p, clean(text), "zh")["rate"], 0)
        en = evaluate.lyric_score(dict(lyrics="a song"), "a Zither Harp song", "en")
        self.assertEqual(en["rate"], 1.)
        means = evaluate.lyric_means({p["id"]: raw, "story-3": en})
        self.assertEqual(means["qq_heldout"]["cer"], raw["rate"])
        self.assertIsNone(means["rich_ood"]["cer"])
        self.assertEqual(means["rich_ood"]["wer"], 1.)
        self.assertEqual(means["ALL"]["n"], 2)

    def test_sweep_and_invalid_audio(self):
        # Exercise actual scoring, panel reuse, selection, skip accounting and
        # atomic reports. Only the GPU, checkpoint and model calls are doubles.
        panel = [dict(id=evaluate.SPECIAL[i] if i < 2 else f"story-{i}", seed=i, group="discard",
                      is_pair=i >= 24, pair_id=i//2, render_audio=i < 12, language="English",
                      target_s=45 if i % 2 == 0 else 75, lyrics="[Verse]\na song", style="folk")
                 for i in range(36)]
        calls = []

        def sample(model, prompts, mode, progress, use_section_guard):
            self.assertTrue(use_section_guard)
            calls.extend((model, mode, p["id"]) for p in prompts)
            result = []
            for p in prompts:
                valid = mode != "r5_guard_v1" or not p["render_audio"]
                result.append(dict(abc_valid=valid, truncated=not valid, stripped_abc=VOCAL+"C16|",
                                   bars=1, T_abc=p["target_s"]+(0 if model == "epoch2" else 8),
                                   end_reason="sampled_abc_end", intervention=False, meter_switches=0,
                                   rest_ratio=0., terminal_empty_bars=0, vocal_rest_ratio=0.))
            return result

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            common.save(out/"prompts.json", panel)
            args = SimpleNamespace(arm_name="Mock", run_dir=out, data_dir=out, eval_base_v4=True)
            pipe = SimpleNamespace(generation_config=SimpleNamespace(semantic=None))
            fake_modules = {"torch": SimpleNamespace(cuda=SimpleNamespace(device_count=lambda: 1)),
                            "yue2.pipeline": SimpleNamespace(ARResult=None, SemanticResult=None),
                            "yue2.storage": SimpleNamespace(identity=None)}
            with patch.dict(sys.modules, fake_modules), \
                    patch.multiple(evaluate, PROMPTS=out/"prompts.json", release_cuda=lambda: None,
                                   probe_batches=lambda _: [], model_for=lambda _, e: e,
                                   probe=lambda *_: dict(n=1, mean_p_abc_end_given_0q=.2),
                                   symbolic_batch=sample), \
                    patch.multiple(evaluate.dp, base_model=lambda: "base", clean_pipeline=lambda: nullcontext(pipe)), \
                    patch("sys.stdout", new=io.StringIO()):
                evaluate.run(args)
            result = common.read(out/"eval_summary.json")
            self.assertEqual(result["best_epoch"], "epoch2")
            self.assertEqual(len(calls), 3*24+12+36+24+36)
            self.assertEqual(result["full_panel"]["Mock-T1"]["n"], 36)
            self.assertEqual(result["pairs"]["Mock-T1"]["mean_slope"], 1.)
            self.assertEqual(result["symbolic"]["Mock-T3-v2guard"]["n"], 24)
            self.assertEqual(result["by_group"]["Mock-T1"]["qq_heldout"]["n"], 2)
            self.assertEqual(result["T4"]["Mock-T3"]["failed"], 12)
            self.assertEqual(result["flacs"], 0)
            self.assertTrue(all(not r["rendered"] for r in common.read(out/"renders.json")))
            self.assertIn("77758-75", (out/"eval_summary.md").read_text())


class PipelineTests(unittest.TestCase):
    def test_grid_and_partial_failure(self):
        clock = [0.]
        starts, ticks = [], []

        def popen(command, env, **kwargs):
            k = int(env["CUDA_VISIBLE_DEVICES"])
            self.assertTrue(env["R5_CACHE_ROOT"].endswith(f"/cache/gpu{k}"))
            self.assertIn(" && exec ", command[-1])
            self.assertEqual("--eval-base-v4" in command[-1], k == 0)
            starts.append((clock[0], k))
            arm = f"R5-{'ABCD'[k]}"
            folder = pipeline.OUT / "runs" / arm
            common.save(folder/"progress.json", dict(stage="train", step=k+1))
            if k != 1:
                common.save(folder/"eval_summary.json", dict(arm_name=arm, status="ok", best_epoch="epoch3"))
            return SimpleNamespace(pid=k+1, poll=lambda: 1 if k == 1 else 0 if clock[0] >= 20 else None)

        def sample():
            ticks.append(clock[0])
            return [dict(low_s=0, avg60=80, used_mib=100, peak_mib=120, util=80) for _ in range(4)]

        with tempfile.TemporaryDirectory() as tmp, patch.object(pipeline, "OUT", Path(tmp)), \
                patch.object(pipeline, "DATA", Path(tmp)/"data"), \
                patch.object(pipeline.subprocess, "Popen", side_effect=popen), \
                patch.object(pipeline, "gpu_uuids", return_value=list("abcd")), \
                patch.object(pipeline.Telemetry, "sample", side_effect=sample), \
                patch.object(pipeline.time, "monotonic", side_effect=lambda: clock[0]), \
                patch.object(pipeline.time, "sleep", side_effect=lambda s: clock.__setitem__(0, clock[0]+s)), \
                redirect_stderr(io.StringIO()):
            runs = pipeline.load_runs()
            self.assertEqual(runs[2]["lr"], 1.5e-5)
            self.assertEqual(runs[3]["beta"], .05)
            self.assertEqual(Path(runs[1]["data_dir"]).name, "pool1_only")
            custom = [dict(arm="R5.5", gpu=3, data_dir="new", beta=.01)]
            self.assertEqual(pipeline.load_runs(json.dumps(custom))[0]["beta"], .01)
            self.assertEqual(pipeline.Supervisor(runs).run(), 1)
            self.assertEqual(starts, [(0, 0), (5, 1), (10, 2), (15, 3)])
            self.assertEqual(ticks, [0, 10, 20])
            status = common.read(Path(tmp)/"train_status.json")
            self.assertEqual(status["status"], "partial")
            self.assertEqual(status["runs"]["R5-B"]["exit_code"], 1)
            self.assertEqual(status["runs"]["R5-D"]["status"], "ok")
            self.assertEqual(status["runs"]["R5-C"]["progress"]["step"], 3)
            self.assertIn("exited with code 1", (Path(tmp)/"runs/R5-B/pipeline.log").read_text())
            self.assertEqual(pipeline.final_status({"a": {"status": "ok"}}), "ok")
            self.assertEqual(pipeline.final_status({"a": {"status": "failed"}}), "failed")


if __name__ == "__main__":
    unittest.main()
