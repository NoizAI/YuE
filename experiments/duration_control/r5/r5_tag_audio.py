"""Partition the harvest once by connected singer groups. Decode ahead of GPU inference."""
import argparse
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from r5_common import (HARVEST, Progress, append, components, exclusions, leaked, read, rows,
                       save, shard_dir, utc, validate_shard, write_rows)
from r5_native import configure_shard_env
from r4_tag_audio import BATCH, FIELDS, MODEL, QUESTION, Tagger, waveform as decode_clip


def partition(items, num_shards):
    groups = components(sorted(items, key=lambda m: m["id"]), lambda m: m["singer_ids"])
    shards = [[] for _ in range(num_shards)]
    for group in sorted(groups, key=lambda g: (-len(g), g[0]["id"])):
        min(shards, key=len).extend(group)
    return shards


def inventory(num_shards):
    blocked = exclusions()
    items, seen = [], set()
    skipped = 0
    for path in sorted(HARVEST.glob("*.meta.json")):
        m = read(path)
        sid = str(m["id"])
        if sid in seen:
            raise ValueError(f"duplicate harvest id {sid}")
        seen.add(sid)
        m["id"] = sid
        m["singer_ids"] = list(map(str, m["singer_ids"]))
        if leaked(dict(id=sid, source_id=m.get("source_id", sid), artists=m["singer_ids"],
                       lyrics="\n".join(x["text"] for x in m["lrc_lines"])), blocked):
            skipped += 1
            continue
        items.append(m)
    if not items:
        raise ValueError(f"empty eligible harvest at {HARVEST}")
    print(utc(), "eligible", len(items), "excluded", skipped, flush=True)
    return partition(items, num_shards)


def prepare(num_shards):
    for k, items in enumerate(inventory(num_shards)):
        write_rows(shard_dir(k) / "audio_inputs.jsonl", items)


def waveform(meta):
    # Both sources point to an already cropped clip. Never apply the offset twice.
    path = HARVEST / f"{meta['id']}.flac"
    if not path.is_file():
        path = Path(meta.get("clip_path") or path)
    if not path.is_file():
        raise FileNotFoundError(path)
    return decode_clip({**meta, "clip_path": str(path)})


def run(shard, num_shards, prepared=False):
    validate_shard(shard, num_shards)
    configure_shard_env(shard)
    folder = shard_dir(shard)
    items = (list(rows(folder / "audio_inputs.jsonl")) if prepared
             else inventory(num_shards)[shard])
    path = folder / "audio_tags.jsonl"
    seen = {m["id"] for m in rows(path)} if path.exists() else set()
    todo = [m for m in items if m["id"] not in seen]
    if len(todo) + len(seen) != len(items):
        raise ValueError("harvest assignment changed since the last run")
    progress = Progress("tag_audio", len(items), initial=len(seen), path=folder / "progress.json")
    tagger = Tagger() if todo else None
    with ThreadPoolExecutor(4) as cpu, path.open("a") as log:
        def prefetch(i):
            return [(m, cpu.submit(waveform, m)) for m in todo[i:i+BATCH]]

        pending = prefetch(0)
        progress.start = time.time()
        for i in range(0, len(todo), BATCH):
            batch, pending = pending, prefetch(i + BATCH)
            answers = tagger.infer([job.result() for _, job in batch])
            for (m, _), result in zip(batch, answers, strict=True):
                bpm = m.get("bpm") or result["bpm_est"]
                meter = m.get("meter") or result["meter_est"]
                assert int(bpm) > 0 and re.fullmatch(r"\d+/\d+", meter)
                append(log, {**m, "tags_audio": result, "bpm": bpm, "meter": meter,
                             "language_hint": m.get("language_hint", "")})
                seen.add(m["id"])
            progress.update(len(seen), operation="tagging")
    assert len(seen) == len(items)
    progress.update(len(seen), operation="complete")
    save(folder / "audio_done.json", dict(shard=shard, total=len(seen), model=MODEL, utc=utc()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--shard", type=int, required=True)
    parser.add_argument("--num-shards", type=int, default=4)
    parser.add_argument("--prepared", action="store_true")
    run(**vars(parser.parse_args()))
