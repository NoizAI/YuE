"""Offline tests. Run with python3 -B test_r5.py on a machine without CUDA or torch."""
import os
import subprocess
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import r5_common as common
import r5_gen_data as gen
import r5_tag_audio as audio
import r5_tag_text as text
import r5_train_lora as train
from r4_filters import rejection


def song(i, artists):
    return dict(id=str(i), singer_ids=artists, singer_names=[], title="", seconds=210,
                lan=[], language_hint="English", genre=[], bpm=92, meter="4/4",
                tags_audio={field: "folk" for field in audio.FIELDS},
                lrc_lines=[dict(t=j*3., text=f"sample line {i} number {j}") for j in range(6)])


class OfflineTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        out = root / "r5"
        out.mkdir()
        common.save(out / "exclusions.json", dict(ids=[f"h{i}" for i in range(299)],
                                                  artists=[f"a{i}" for i in range(205)]))
        common.save(out / "prompts.json", [dict(id=f"eval{i}", source_id=f"s{i}", lyrics=f"held {i}")
                                           for i in range(36)])
        for target, values in [(common, dict(OUT=out, ROOT=root, DATA=out / "data", SHARDS=out / "shards",
                                             EXCLUSIONS=out / "exclusions.json", PROMPTS=out / "prompts.json")),
                               (text, dict(DATA=out / "data")), (gen, dict(DATA=out / "data")),
                               (audio, dict(HARVEST=out / "harvest"))]:
            context = patch.multiple(target, **values)
            context.start()
            self.addCleanup(context.stop)

    def test_exclusions(self):
        self.assertFalse((common.ROOT / "data_prep").exists())
        blocked = common.exclusions()
        for changes in (dict(id="eval3"), dict(source_id="h1"), dict(lyrics="held 2"), dict(artists=["a7"])):
            self.assertTrue(common.leaked({**dict(id="new", lyrics="new", artists=[]), **changes}, blocked))

    def test_catalog(self):
        audio.HARVEST.mkdir()
        people = [["x"], ["y"], ["y", "x"], ["a0"]] + [[f"person{i}"] for i in range(16)]
        for i, artists in enumerate(people):
            common.save(audio.HARVEST / f"{i}.meta.json", song(i, artists))
        pieces = audio.inventory(4)
        self.assertEqual(sum(map(len, pieces)), 19)
        self.assertEqual(pieces, audio.partition([r for p in reversed(pieces) for r in p], 4))
        self.assertTrue(any({"0", "1", "2"} <= {r["id"] for r in p} for p in pieces))
        for k, shard in enumerate(pieces):
            folder = common.shard_dir(k)
            common.write_rows(folder / "audio_tags.jsonl", shard)
            result = dict(language="English", sections=[[1, "Chorus"]])
            common.write_rows(folder / "sections.jsonl", [dict(id=r["id"], result=result) for r in shard])
        report = text.curate(4, 12)
        self.assertEqual((report["accepted"], report["short"]), (19, 12))
        owners = {}
        for k in range(4):
            catalog = list(common.rows(common.shard_dir(k) / "curated_catalog.jsonl"))
            self.assertEqual(sum(r["form"] == "short" for r in catalog), 3)
            for r in catalog:
                for artist in r["artists"]:
                    self.assertEqual(owners.setdefault(artist, k), k)
                if r["form"] == "short":
                    self.assertTrue(116 <= r["bpm"] <= 138)
        self.assertEqual(owners["x"], owners["y"])

    def test_resume(self):
        folder = common.shard_dir(2)
        common.write_rows(folder / "raw_pool1.jsonl", [
            [dict(id=f"r5s2-native-{i}", source_id="q", rejection="invalid")] for i in (104, 7)])
        common.write_rows(folder / "curated_catalog.jsonl", [
            dict(source_id="q", artists=["q"], language="English", lyrics="example", n_lines=6,
                 group="qq", pop=False, genre="folk", form="short", style="folk", structure="Verse",
                 bpm=120, vocal="low", meter="4/4", seconds=200)])
        pool = gen.Pool(1, 2)
        self.addCleanup(pool.raw.close)
        self.addCleanup(pool.good.close)
        scheduler = gen.Candidates(pool)
        self.assertIsNone(scheduler.next("270"))
        p = scheduler.next("45")
        self.assertEqual(p["id"], "r5s2-native-105")
        self.assertEqual(p["seed"], common.SEED + 300105)
        self.assertEqual(scheduler.tried["q"], 3)
        self.assertEqual(common.read(folder / "progress.json")["stage"], "pool1")
        base = dict(abc_valid=True, truncated=False, silence=False, both_rest=0, seen_outro=False,
                    terminal_empty_bars=0, meter_switches=0, pool=1)
        self.assertIsNone(rejection(dict(base, T_abc=30)))
        self.assertEqual(rejection(dict(base, T_abc=60)), "no_outro")

    def test_merge(self):
        folder = common.shard_dir(0)
        legacy = common.OUT / "import"
        legacy.mkdir()
        parents = [dict(id=f"p{i}", source_id=f"src{i}", artists=[f"singer{i}"], lyrics=f"item{i}",
                        pool=1, replay=False, style="folk", language="English",
                        stripped_abc="% verse\nV: Vocal\nC16|", bucket=str(common.BUCKETS[i % 6]),
                        zero_prefix=True, roundtrip=True) for i in range(30)]
        def pair(parent):
            return [{**parent, "pool": 2, "parent": parent["id"], "direction": direction,
                     "id": f"{parent['id']}-alt-{n}"} for n, direction in [(40, "compressed"), (90, "stretched")]]

        common.write_rows(folder / "pool1.jsonl", parents)
        common.write_rows(folder / "pool2.jsonl", pair(parents[0]))
        duplicate = dict(parents[0], id="legacy")
        common.write_rows(legacy / "pool1.jsonl", [duplicate])
        common.write_rows(legacy / "pool2.jsonl", pair(duplicate))
        summary = gen.merge_split(1, legacy, 6, .35)
        self.assertEqual(summary["accepted"], 32)
        self.assertEqual(summary["inputs"][1]["dropped_children"], 2)
        self.assertEqual(summary["replay"], round(.35*26))
        self.assertEqual(summary["val_buckets"], Counter(map(str, common.BUCKETS)))
        self.assertEqual(summary["zero_prefixes"], summary["val_buckets"])

    def test_weight_map_and_reference_bypass(self):
        cfg = train.parse_args(["--run-name", "check", "--weights", "1.1,2,3,5"])
        w = train.parse_weights(cfg.weights)
        old, types = [0., 1., 1.5, 0., 4., 6.], [0, 0, 1, 0, 2, 3]
        self.assertEqual(train.weight_map(old, types, w), [0., 1.1, 2., 0., 3., 5.])
        self.assertEqual(train.weight_map(old, types, w, True), [0., 1., 1., 0., 1., 1.])
        self.assertIsNone(train.reference(None, None, None, cfg.beta))

    def test_nonzero_visible_gpu(self):
        for k in (1, 2, 3):
            subprocess.run([sys.executable, "-B", "-c",
                            "import sys, r5_native, r4_decode; assert 'r2_native' not in sys.modules"],
                           cwd=common.HERE, env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(k)), check=True)


if __name__ == "__main__":
    unittest.main()
