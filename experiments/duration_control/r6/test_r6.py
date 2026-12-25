"""Offline R6 contracts. No model downloads, CUDA or live workers."""
import math
import re
import sys
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import r6_common as common
import r6_decode as decode
import r6_eval_run as evaluate
import r6_gen_bo_data as gen
import r6_pipeline as pipeline
import r6_train_lora as train


# A deterministic tokenizer exercises the real R4 clock insertion, parser and
# reversibility check without opening a checkpoint or a BPE vocabulary.
class CharTokenizer:
    def encode(self, text):
        return list(map(ord, text))

    def decode(self, ids):
        return "".join(map(chr, ids))


TOK = CharTokenizer()
ABC = ('X:1\nT:\nM:4/4\nL:1/16\nQ:1/4=120\n'
       'V: Vocal clef=treble name="Vocal Melody" snm="Vocal"\n'
       'V: Ins clef=treble name="Ins Melody" snm="Inst."\nK:C\n'
       '% verse\nV: Vocal\n"C"C16|\nV: Ins\nC16|\n')


def prompt(i, bucket=45):
    n = 12 if bucket <= 105 else 20
    return dict(id=f"row-{i}", source_id=f"s{i}", language=("English", "Mandarin", "Spanish")[i % 3],
                genre=("pop", "jazz")[i % 2], style="singing", n_lines=n, pool=1, replay=False,
                bucket=str(bucket), target_s=bucket, seed=123 + i,
                lyrics="[Verse]\n" + "\n".join(f"phrase {i} line {j}" for j in range(n)))


def candidate(**changes):
    row = dict(abc_valid=True, truncated=False, T_abc=45, bars=1, stripped_abc=ABC,
               motif_repetition=.2, vocal_sung_pct=.8, max_consec_sung_rest=1,
               seen_outro=True, section_alignment=1., mean_base_nll=1., bo_penalty=.5)
    return {**row, **changes}


class R6Tests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_bo_penalty_and_coverage(self):
        p = prompt(1)
        score = lambda **kw: common.bo_penalty(p, candidate(**kw))
        self.assertEqual(score(), .5)
        self.assertLess(score(), score(mean_base_nll=2.))
        self.assertEqual(score(mean_base_nll=float("nan")), 0.)
        self.assertAlmostEqual(score(T_abc=47, max_consec_sung_rest=4, vocal_sung_pct=.4,
                                     motif_repetition=.75, seen_outro=False, section_alignment=.98), 15.)
        for bad in ({"abc_valid": False}, {"truncated": True}, {"T_abc": None}):
            self.assertEqual(score(**bad), 1e6)
        self.assertEqual(common.bar_density('V: Vocal\n"C"z16|Z2|D16|\n'), (4, 1, .25))
        text = {"lyrics": "[Verse]\nfirst line\nmiddle words\nlast two"}
        cov = common.lyric_coverage(text, "Zither Harp FIRST line middle last two", "en")
        self.assertAlmostEqual(cov["lyric_recall"], 5/6)
        self.assertEqual((cov["first_line_hit"], cov["last_line_hit"]), (1, 1))
        cov = common.lyric_coverage(text, "first line two", "en")
        self.assertEqual(cov["last_line_hit"], 0)
        self.assertEqual(common.lyric_coverage({"lyrics": "[Verse]\n春天\n花开"}, "春天花開",
                                                "zh")["lyric_recall"], .75)
        self.assertEqual(common.lcs_len("aba", "baa"), 2)
        self.assertEqual(common.line_hit("abcde", "ace"), 1)

    def test_prepare_catalog_and_merge(self):
        src, data, out = self.root / "src", self.root / "shards", self.root / "clean"
        src.mkdir()
        prompts = self.root / "prompts.json"
        val, panel = prompt(900), prompt(901)
        common.write_rows(src / "val.jsonl", [val])
        common.save(prompts, [panel])
        originals = [prompt(i*100 + j, b) for i, b in enumerate(common.BUCKETS) for j in range(16)]
        bad = []
        for i, held in enumerate((val, panel)):
            bad.extend([dict(prompt(700 + i), source_id=held["source_id"]),
                        dict(prompt(710 + i), id=held["id"]),
                        dict(prompt(720 + i), lyrics=held["lyrics"].upper().replace(" ", ", "))])
        # Deliberately visit the counterfactual and replay copies first.
        copies = [dict(p, id=p["id"] + "-alt", pool=2, natural_s=p["target_s"]) for p in originals]
        copies += [dict(p, id=p["id"] + "-old", replay=True) for p in originals]
        common.write_rows(src / "train.jsonl", copies + bad + originals)
        summary = gen.prepare_catalog(src, data, 72, 4, prompts)
        self.assertEqual(summary["sources"], len(originals))
        self.assertEqual((summary["pool1"], summary["pool2"]), (48, 24))
        self.assertEqual(summary["shard_sizes"], [18]*4)
        self.assertTrue(summary["zero_leakage"])
        self.assertEqual(summary["identity_overlap"], 0)
        _, blocked = gen.exclusions(src, prompts)
        for r in bad:
            with self.assertRaises(ValueError):
                gen.check_leaks([r], blocked)
        keys = set()
        for k in range(4):
            jobs = list(common.rows(data / f"catalog_shard_{k}.jsonl"))
            self.assertEqual([p["target_s"] for p in jobs], [b for b in common.BUCKETS for _ in range(3)])
            entries = []
            for j, p in enumerate(jobs):
                target = p["target_s"]
                keys.add((p["source_id"], target))
                self.assertFalse(p["parent"].endswith(("-alt", "-old")))
                delta = abs(common.BUCKETS.index(p["natural_bucket"]) - common.BUCKETS.index(target))
                self.assertEqual(delta, p["pool"] - 1)
                if p["pool"] == 2:
                    lo, hi = gen.LINE_BOUNDS[target]
                    self.assertTrue(lo <= p["n_lines"] <= hi)
                if k == 0 and j < 2:
                    entries.append(dict(p, status="rejected"))
                else:
                    entries.append(dict(p, **candidate(T_abc=target), pass_accepted=1, status="accepted"))
            common.write_rows(data / f"shard_{k}.jsonl", entries)
        self.assertEqual(len(keys), 72)
        result = gen.merge_split(data, out, .30, 4, src, prompts, TOK)
        self.assertEqual((result["cond"], result["replay"], result["train"]), (70, 30, 100))
        self.assertEqual(result["roundtrip_rate"], 1.)
        self.assertTrue(result["zero_leakage"])
        self.assertEqual(result["identity_overlap"], 0)
        self.assertAlmostEqual(result["acceptance_rate"], 70/72)
        self.assertEqual((out / "val.jsonl").read_bytes(), (src / "val.jsonl").read_bytes())
        train_rows = list(common.rows(out / "train.jsonl"))
        self.assertEqual(len({r["id"] for r in train_rows}), 100)
        self.assertTrue(all(r["roundtrip"] and r["replay"] == r["id"].endswith("_replay")
                            for r in train_rows))
        replay = [r for r in train_rows if r["replay"]]
        self.assertEqual(replay, gen.sample_replay(train_rows[:70], .30))

    def test_quality_gates_and_roundtrip_rejection(self):
        job = dict(prompt(1), job_id="j1")
        invalid = candidate(truncated=True, mean_base_nll=.001)
        low = candidate(mean_base_nll=1.)
        none = candidate(mean_base_nll=None)
        self.assertEqual(gen.nll_filter([invalid, low, low, candidate(mean_base_nll=1.36), none]),
                         [low, low, none])
        self.assertEqual(gen.nll_filter([candidate(mean_base_nll=2.51)]), [])
        borderline = candidate(T_abc=47.5, motif_repetition=.58, vocal_sung_pct=.50,
                               seen_outro=False, section_alignment=.99, max_consec_sung_rest=3)
        self.assertIsNone(gen.select(job, [borderline]*4, TOK))
        self.assertEqual(gen.select(job, [borderline]*8, TOK)["pass_accepted"], 2)
        worse = dict(borderline, vocal_sung_pct=.49, bo_penalty=.1)
        self.assertEqual(gen.select(job, [worse] + [borderline]*7, TOK)["status"], "rejected")
        broken = candidate(stripped_abc="bad ABC")
        self.assertIsNone(gen.select(job, [broken]*4, TOK))
        result = gen.select(job, [broken]*8, TOK)
        self.assertEqual(result["status"], "rejected")
        self.assertIn("roundtrip", result["reason"])
        self.assertEqual(gen.select(job, [broken, low, none, invalid], TOK)["pass_accepted"], 1)

    def test_adaptive_admission_and_resume(self):
        jobs = [dict(prompt(i), job_id=str(i), base_seed=common.SEED + 10000*i) for i in range(3)]
        catalog = {j["job_id"]: j for j in jobs}
        seen = []

        def decode_three(model, prompts, mode, progress, **kwargs):
            self.assertEqual(mode, "base_guard_v5")
            self.assertTrue(all(kwargs.values()))
            output = []
            for p in prompts[:3]:
                self.assertEqual(p["seed"], p["base_seed"] + p["k"]*1000)
                seen.append((p["job_id"], p["k"]))
                output.append(candidate(abc_valid=p["job_id"] != "2", seen_outro=p["job_id"] == "0"))
            return output

        common.write_rows(self.root / "catalog_shard_0.jsonl", jobs)
        common.save(self.root / "catalog_summary.json", dict(num_shards=1, shard_sizes=[3]))
        progress = gen.ShardProgress(0, self.root, catalog, [])
        path = self.root / "shard_0.jsonl"
        with patch.object(gen, "symbolic_batch_with_nll", decode_three), path.open("w") as journal:
            gen.generate(None, TOK, jobs, 2, progress, journal)
        self.assertEqual(len(seen), 20)
        self.assertEqual(set(seen), {(str(i), k) for i in range(3) for k in range(4 if i == 0 else 8)})
        self.assertEqual([r["status"] for r in common.rows(path)], ["accepted", "accepted", "rejected"])
        before = path.read_bytes()
        with patch.object(evaluate.ev.dp, "base_model", side_effect=AssertionError("reload")):
            gen.shard(0, 1, data_dir=self.root)
        self.assertEqual(path.read_bytes(), before)
        stats = common.read(progress.path)
        self.assertEqual([stats[k] for k in ("status", "done_jobs", "accepted", "gold_pass1",
                                             "rejected", "attempts_candidates")], ["ok", 3, 2, 1, 1, 20])
        self.assertEqual(stats["per_bucket_done"], {"45": 3})
        self.assertEqual(stats["per_bucket_accepted"], {"45": 2})


    def test_lora_regex_and_weights(self):
        names = [f"model.layers.{i}.{prefix}{scope}.{proj}_proj"
                 for i in range(30) for prefix in ("", "nar_")
                 for scope, projs in (("self_attn", "qkvo"), ("mlp", ["gate", "up", "down"]))
                 for proj in projs]
        for start, scope, modules in ((16, "attn", 48), (20, "attn", 32), (0, "full", 196),
                                      (16, "full", 84), (27, "attn", 4)):
            regex = train.target_regex(start, scope)
            matches = [n for n in names if re.fullmatch(regex, n)]
            self.assertEqual(len(matches), modules)
            self.assertFalse(any("nar_" in n for n in matches))
            self.assertEqual(len({(n, ab) for n in matches for ab in "AB"}), 2*modules)
        w = train.parse_weights(train.DEFAULT_WEIGHTS)
        for invalid in ("0,0,1,2", "-1,1,2,3", "nan,1,2,3", "0,2,3", "0,1,2,inf"):
            with self.assertRaises(ValueError):
                train.parse_weights(invalid)
        kinds, original = [0, 0, 1, 0, 2, 3], [0., 1., 1.5, 0., 4., 6.]
        self.assertEqual(train.weight_map(original, kinds, w), [0., 0., 1.5, 0., 4., 8.])
        self.assertEqual(train.weight_map(original, kinds, w, True), [0.]*6)
        self.assertEqual(train.weight_map(original, kinds, w, True, .25), [0., .25, .25, 0., .25, .25])
        p = dict(prompt(3), stripped_abc=ABC, target_s=2)
        with patch.object(train, "tokenizer", return_value=TOK):
            cond = train.annotate_r6(p, w)
            replay = train.annotate_r6(dict(p, replay=True), w)
        b = train.pack([replay])
        self.assertEqual(b.denominator, 0.)
        self.assertEqual(len(b.idx), b.kl_count)
        self.assertEqual(len(b.idx), len(ABC) + 1)
        self.assertTrue(b.kl_mask.all())
        a = train.pack([cond])
        self.assertGreater(a.denominator, 0.)
        self.assertTrue(np.array_equal(a.kl_mask, a.types == 0))
        self.assertTrue(np.all(a.weights[a.kl_mask] == 0))
        self.assertTrue(np.all(a.weights[~a.kl_mask] > 0))
        self.assertGreater(a.counts[3], 0)
        self.assertTrue(np.any(~cond[3] & (cond[2] == 0)))
        # Verify the '%' immediately after the forced budget clock is structural (types==1, kl==False).
        raw_tokens = cond[0].tolist()
        raw_text = "".join(chr(t) if 0 <= t < 128 else "?" for t in raw_tokens)
        b_start = raw_text.index("% [budget:")
        budget_end = raw_text.index("\n", b_start)
        post_idx = budget_end + 1
        self.assertEqual(chr(raw_tokens[post_idx]), "%")
        self.assertEqual(int(cond[2][post_idx]), 1)
        self.assertFalse(bool(cond[3][post_idx]))
        # Verify unclocked annotation keeps [Duration] prompt, injects zero clocks, marks sections & ABC_END.
        with patch.object(train, "tokenizer", return_value=TOK):
            unclk = train.annotate_r6(p, w, unclocked=True)
        unclk_text = "".join(chr(t) if 0 <= t < 128 else "?" for t in unclk[0].tolist())
        self.assertIn("[Duration]", unclk_text)
        self.assertNotIn("[budget:", unclk_text)
        self.assertNotIn("[left=", unclk_text)
        self.assertEqual(int(unclk[2][-1]), 3)
        self.assertFalse(bool(unclk[3][-1]))
        sec_idx = unclk_text.index("% verse")
        self.assertEqual(int(unclk[2][sec_idx]), 1)
        self.assertFalse(bool(unclk[3][sec_idx]))
        self.assertTrue(np.any(unclk[3] & (unclk[2] == 0)))
        self.assertFalse(np.any(unclk[3] & (unclk[2] != 0)))
        both = train.pack([cond, replay])
        self.assertEqual(len(both.idx), len(a.idx) + len(b.idx))
        self.assertEqual(both.positions[0, len(cond[0])], 0)
        weight, n = train.window_totals([a, b])
        self.assertEqual((weight, n), (a.denominator, a.kl_count + b.kl_count))
        self.assertEqual(train.loss_scales(.25, weight, n), (1 / a.denominator, .25/n))
        self.assertEqual(train.loss_scales(.25, 0, b.kl_count), (0., .25/b.kl_count))
        self.assertEqual(train.loss_scales(.25, 2, 0), (.5, 0.))
        self.assertEqual(train.loss_scales(0., 2, n), (.5, 0.))
        self.assertEqual(train.parse_args(["--run-name", "x", "--beta", "0"]).replay_ce_weight, .25)
        self.assertEqual(train.parse_args(["--run-name", "x"]).replay_ce_weight, 0.)

    def test_pipeline_configs(self):
        expected = [(16, 8, 16, 4e-5, 0., .25, 0., 3, False),
                    (16, 8, 16, 4e-5, .15, .25, 0., 3, False),
                    (20, 4, 8, 6e-5, .15, .25, 0., 3, False),
                    (16, 8, 16, 3e-5, .25, 0., .25, 3, False)]
        for k, arm in enumerate(("R6-A", "R6-B", "R6-C", "R6-D")):
            self.assertEqual(pipeline.ARMS[arm]["gpu"], k)
            cmd, eval_cmd = pipeline.commands(arm)
            config = train.parse_args(cmd[2:])
            start, rank, alpha, lr, w0, beta, replay, epochs, unclocked = expected[k]
            self.assertEqual((config.start_layer, config.rank, config.alpha, config.lr,
                              config.beta, config.replay_ce_weight, config.epochs, config.unclocked),
                             (start, rank, alpha, lr, beta, replay, epochs, unclocked))
            self.assertEqual(train.parse_weights(config.weights), (w0, 1.5, 4., 8.))
            self.assertEqual(config.target_scope, "attn")
            self.assertIn("--save-every-epoch", cmd)
            self.assertEqual(evaluate.parse_args(eval_cmd[2:]).run_dir, config.out_dir)
            env = pipeline.worker_env(k, self.root)
            cache = self.root / "cache" / f"gpu{k}"
            self.assertEqual(env["CUDA_VISIBLE_DEVICES"], str(k))
            self.assertEqual(Path(env["R6_CACHE_ROOT"]), cache)
            self.assertNotIn("/dev/shm", env["R6_CACHE_ROOT"])
            for var in ("TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR", "TMPDIR"):
                self.assertEqual(Path(env[var]).parent, cache)
        r61_expected = [
            ("R6.1-A", 0, 0, "attn", 8, 16, 5e-5, (.15, 2., 4., 8.), .20, 0., 4, False),
            ("R6.1-B", 1, 16, "full", 8, 16, 5e-5, (.15, 2., 4., 8.), .20, 0., 4, False),
            ("R6.1-C", 2, 0, "attn", 4, 8, 6e-5, (.15, 2., 4., 8.), .10, 0., 4, False),
            ("R6.1-D", 3, 16, "attn", 8, 16, 4e-5, (.50, 2., 4., 8.), .20, 0., 4, True),
        ]
        self.assertEqual(pipeline.parse_args(["--skip-data"]).only_arms, list(pipeline.DEFAULT_ARMS))
        for arm, gpu, start, scope, rank, alpha, lr, weights, beta, replay, epochs, unclocked in r61_expected:
            self.assertEqual(pipeline.ARMS[arm]["gpu"], gpu)
            cmd, eval_cmd = pipeline.commands(arm)
            config = train.parse_args(cmd[2:])
            self.assertEqual((config.start_layer, config.target_scope, config.rank, config.alpha,
                              config.lr, config.beta, config.replay_ce_weight, config.epochs, config.unclocked),
                             (start, scope, rank, alpha, lr, beta, replay, epochs, unclocked))
            self.assertEqual(train.parse_weights(config.weights), weights)
            ev_cfg = evaluate.parse_args(eval_cmd[2:])
            self.assertEqual(ev_cfg.unclocked, unclocked)
        parsed = pipeline.parse_args(["--skip-data", "--only-arms", "R6.1-A,R6.1-C"])
        self.assertTrue(parsed.skip_data)
        self.assertEqual(parsed.only_arms, ["R6.1-A", "R6.1-C"])
        for statuses, outcome in ((["ok"]*4, "ok"), (["failed"]*4, "failed"),
                                  (["ok", "failed"], "partial"), (["partial"], "partial")):
            self.assertEqual(pipeline.final_status({i: dict(status=s) for i, s in enumerate(statuses)}),
                             outcome)

    def test_supervisor_partial_failure(self):
        telemetry = SimpleNamespace(sample=lambda: [dict(avg60=90, low_s=0)]*4)
        supervisor = pipeline.Supervisor()
        supervisor.telemetry = telemetry
        for k in range(2):
            common.save(self.root / f"shard_{k}_progress.json",
                        dict(done_jobs=2, total_jobs=2, accepted=1, rejected=1,
                             per_bucket_done={"45": 2}, per_bucket_accepted={"45": 1}))
        with patch.object(pipeline, "OUT", self.root), patch.object(pipeline, "SHARDS", self.root):
            supervisor.states = {f"shard_{k}": dict(gpu=k, status="running") for k in range(2)}
            supervisor.children = {"shard_0": SimpleNamespace(poll=lambda: 0),
                                   "shard_1": SimpleNamespace(poll=lambda: 1)}
            supervisor.collect()
            supervisor.publish(pipeline.final_status(supervisor.states))
        status = common.read(self.root / "status.json")
        self.assertEqual(status["status"], "partial")
        self.assertEqual(status["workers"]["shard_1"]["status"], "failed")
        self.assertEqual(status["per_bucket_accepted"], {"45": 2})

    def test_epoch_rank_and_coverage(self):
        score = dict(within_5s_all=.75, MAE_s=3.)
        probe = dict(mean_p_abc_end_given_0q=.02)
        rank = evaluate.epoch_rank(score, probe)
        self.assertGreater(rank, evaluate.epoch_rank(dict(score, within_5s_all=.74, MAE_s=1.), probe))
        self.assertGreater(rank, evaluate.epoch_rank(dict(score, MAE_s=4.), probe))
        self.assertLess(rank, evaluate.epoch_rank(score, dict(mean_p_abc_end_given_0q=.03)))
        common.save(self.root / "training.json", dict(trainable_params=100, start_layer=16, rank=8,
                    alpha=16, target_scope="attn", beta=0., weights=[.25, 1.5, 4., 8.]))
        common.write_rows(self.root / "train_trace.jsonl", [
            dict(operation="validation", epoch=i, val_kl_music=i/10, val_kl_music_vanilla=i/5)
            for i in (1, 2, 3)])
        meta = evaluate.training_info(self.root, "epoch2")
        self.assertEqual((meta["val_kl_music"], meta["val_kl_music_vanilla"]), (.2, .4))
        p = dict(id="story-x", lyrics="words here\nlast line")
        asr = {"story-x": dict(language="en", transcript=p["lyrics"], metric="wer", rate=0.)}
        _, scores = evaluate.coverage_report([p], [dict(candidate(), id="story-x")], asr, asr)
        self.assertEqual(scores["ALL"]["lyric_recall"], 1.)
        self.assertEqual(scores["rich_ood"]["wer_clean"], 0.)
        self.assertIsNone(scores["ALL"]["cer_clean"])


    def test_evaluation_handoff(self):
        # Exercise the real panel order, rank, slope, aggregation and report path.
        calls = []
        args = SimpleNamespace(run_dir=self.root, arm_name="R6-C", data_dir=self.root, unclocked=False)
        for e in range(1, 4):
            (self.root / "checkpoints" / f"epoch{e}").mkdir(parents=True, exist_ok=True)
        common.save(self.root / "training.json", dict(
            trainable_params=200, start_layer=20, target_scope="attn", rank=4, alpha=8,
            beta=.25, weights=[.15, 1.5, 4., 8.],
            validation=[dict(epoch=e, val_kl_music=e / 10) for e in range(1, 4)]))

        def plans(model, prompts, mode, arm, path, progress):
            calls.append((model, mode, len(prompts)))
            return [dict(evaluate.ev.fields(p), **candidate(T_abc=p["target_s"] + (
                6 if model == "epoch1" else 1)), end_reason="sampled_abc_end",
                intervention=False, terminal_empty_bars=0, meter_switches=0, rest_ratio=0.,
                vocal_rest_ratio=0., sung_count=1, aligned=1, repeated_vocal_bars=0,
                vocal_bars=1, intro_redirects=1, interlude_redirects=0, interlude_exits=0)
                    for p in prompts]

        def audio_eval(out, panel, generated):
            items = [dict(r, rendered=True, screened=True, T_audio=r["T_abc"])
                     for r in generated if r["render_audio"]]
            self.assertEqual(len(items), 12)
            return items, items

        def transcribe(out, panel, renders):
            scores = {}
            for r in renders:
                zh = r["language"] == "Mandarin"
                scores[r["id"]] = dict(language="zh" if zh else "en", metric="cer" if zh else "wer",
                                       rate=.1, transcript="test")
            return scores, scores

        cpu = SimpleNamespace(cuda=SimpleNamespace(device_count=lambda: 1))
        with patch.dict(sys.modules, torch=cpu), patch.object(
                evaluate, "plans", plans), patch.multiple(
                evaluate.ev, probe_batches=lambda _: [], model_for=lambda _, e: e,
                probe=lambda e, _: dict(mean_p_abc_end_given_0q=.8 if e == "epoch2" else .6),
                release_cuda=lambda: None, audio_eval=audio_eval, transcribe=transcribe):
            evaluate.run(args)
        result = common.read(self.root / "summary.json")
        self.assertEqual(calls, [(f"epoch{i}", "clock_only", 24) for i in range(1, 4)] +
                         [("epoch2", "clock_only", 12), ("epoch2", "r5_guard_v2", 24)])
        self.assertEqual((result["best_epoch"], result["val_kl_music"]), ("epoch2", .2))
        self.assertEqual(result["t1_slope"], 1.)
        self.assertEqual(result["symbolic"]["R6-C-T3-v2"]["intro_redirects"], 24)
        self.assertEqual(result["coverage_summary"]["ALL"]["n"], 12)
        self.assertEqual(len(common.read(self.root / "R6-C-T3-v2.json")), 24)
        self.assertIn("epoch2", (self.root / "eval_summary.md").read_text())

    def test_split_reuses_prefix(self):
        class States(np.ndarray):
            def detach(self):
                return self

            def index_select(self, axis, idx):
                return self.take(idx, axis)

        calls = []

        def layer(x, cos, sin, cache, layer_idx, **kw):
            calls.append(layer_idx)
            return x + 1

        backbone = SimpleNamespace(embed_tokens=lambda ids: ids.view(States),
                                   rotary_emb=lambda pos: (0, 0), layers=[layer]*28, norm=lambda x: x)
        model = SimpleNamespace(r6_start_layer=16, model=backbone)
        b = SimpleNamespace(ids=np.zeros((1, 4, 2)), positions=None, cu=None, idx=[1, 2], kl_count=2)
        net = SimpleNamespace(disable_adapter=nullcontext)
        with patch.dict(sys.modules, torch=SimpleNamespace(no_grad=nullcontext)):
            active, ref = train.hidden_split(net, model, b, True)
            self.assertEqual(calls, list(range(28)) + list(range(16, 28)))
            self.assertTrue(np.array_equal(active, ref))
            self.assertTrue(np.all(active == 28))
            calls.clear()
            _, ref = train.hidden_split(net, model, b, False)
            self.assertIsNone(ref)
            self.assertEqual(calls, list(range(28)))

    def test_raw_nll_before_mask(self):
        # Minimal array-backed graph with an aligned stop, a sampled end and
        # a two-draw row. Masking overwrites logits that must stay in the NLL.
        class Tensor(np.ndarray):
            device = "cpu"

            def float(self):
                return self.astype(float)

            def gather(self, axis, idx):
                return np.take_along_axis(self, idx, axis=axis)

            def index_select(self, axis, indices):
                return np.take(self, indices, axis=axis)

            def index_add_(self, axis, indices, other):
                self[indices] += other

        def tensor(values, **kwargs):
            return np.asarray(values).view(Tensor)

        def log_softmax(x, dim):
            return x - np.log(np.exp(x).sum(axis=dim, keepdims=True))

        torch = SimpleNamespace(tensor=tensor, zeros=lambda n, **kw: tensor(np.zeros(n)),
                                Generator=lambda **kw: SimpleNamespace(manual_seed=lambda s: s),
                                float32=np.float32, stack=np.stack, inference_mode=nullcontext)
        nn = SimpleNamespace(functional=SimpleNamespace(log_softmax=log_softmax))

        class Graph:
            device = "cpu"

            def __init__(self, *args, **kwargs):
                pass

            def prefill(self):
                return tensor([[0., 0., math.log(2.)]]*3)

            def step_batch(self, tokens):
                return tensor([[0., math.log(3.), 0.]]*3)

            def close(self):
                pass

        class Guard:
            guarded, error, outro_source = True, None, None

            def __init__(self, target, *args, **kwargs):
                self.target = target

            def force_end(self):
                return self.target == 45

            def mask(self, scores, step, limit):
                scores[0, 1 if self.target == 75 or step else 0] = 100.

            def sampled_end(self, *args):
                self.end_reason = "sampled_abc_end"

            def feed(self, text):
                return ""

            def report(self):
                return {}

        modules = {"torch": torch, "torch.nn": nn,
                   "yue2.batching": SimpleNamespace(BatchGraphAR=Graph),
                   "yue2.cuda_graph": SimpleNamespace(GraphAR=Graph)}
        model = SimpleNamespace(config=SimpleNamespace(vocab_size=3),
                                model=SimpleNamespace(embed_tokens=SimpleNamespace(weight=tensor([0]))))
        prompts = [prompt(i, b) for i, b in enumerate(common.BUCKETS[:4])]
        with patch.dict(sys.modules, modules), patch.multiple(
                decode, tokenizer=lambda: TOK, R5ClockGuard=Guard,
                make_abc_allowed_mask=lambda *a: tensor([0]),
                fast_sample_abc=lambda scores, *a: scores.argmax(),
                describe=lambda *a, **kw: dict(abc_valid=False)), patch.multiple(
                    decode.dp, ABC_END=1, admit=lambda *a: (3, {})):
            result = decode.symbolic_batch_with_nll(model, prompts, "base_guard_v5")
            untracked = decode.symbolic_batch_with_nll(model, prompts, "base_guard_v5", track_nll=False)
            seen_prompts = []
            def capture_prompt(p, tok, duration):
                seen_prompts.append(duration)
                return [0]
            with patch.object(decode, "prompt_ids", capture_prompt):
                po = decode.symbolic_batch_with_nll(model, prompts, "prompt_only", track_nll=False)
                pg = decode.symbolic_batch_with_nll(model, prompts, "prompt_guard_v5", track_nll=False)
        self.assertEqual(len(po), 3)
        self.assertEqual(len(pg), 3)
        self.assertEqual(seen_prompts, [True]*8)
        self.assertEqual(len(result), 3)
        self.assertIsNone(result[0]["mean_base_nll"])
        self.assertAlmostEqual(result[1]["mean_base_nll"], math.log(4))
        self.assertAlmostEqual(result[2]["mean_base_nll"], (math.log(4) + math.log(5/3))/2)
        self.assertTrue(all(r["mean_base_nll"] is None for r in untracked))


if __name__ == "__main__":
    unittest.main()
