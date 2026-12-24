"""Shard-local structured section tagging and one global, artist-disjoint curation."""
import argparse
import hashlib
import json
import re
from collections import Counter

from r5_common import (DATA, SEED, Progress, append, components, exclusions, leaked, rows, save,
                       shard_dir, utc, validate_shard, write_rows)
from r5_native import configure_shard_env
from r2_prompts import key
from r4_tag_text import MODEL, NAMES, assemble, clean, question, short_candidate


def section(shard, num_shards=4):
    validate_shard(shard, num_shards)
    configure_shard_env(shard)
    folder = shard_dir(shard)
    path = folder / "sections.jsonl"
    audio = list(rows(folder / "audio_tags.jsonl"))
    seen = {x["id"] for x in rows(path)} if path.exists() else set()
    pending = [m for m in audio if m["id"] not in seen]
    if len(seen) + len(pending) != len(audio):
        raise ValueError("section journal contains a different shard")
    progress = Progress("tag_text_section", len(audio), initial=len(seen), path=folder / "progress.json")
    if pending:
        from vllm import LLM, SamplingParams
        from vllm.sampling_params import StructuredOutputsParams

        llm = LLM(model=MODEL, dtype="bfloat16", max_model_len=16384, max_num_seqs=32,
                  gpu_memory_utilization=.80, seed=SEED)
        try:
            token = llm.get_tokenizer()
            grammar = (r'\{"language":"[A-Za-z -]{2,32}","sections":\[\[1,"(' + "|".join(NAMES) +
                       r')"\](,\[[1-9][0-9]{0,3},"(' + "|".join(NAMES) + r')"\]){0,24}\]\}')
            params = SamplingParams(temperature=0, max_tokens=512,
                                    structured_outputs=StructuredOutputsParams(regex=grammar))
            with path.open("a") as log:
                for i in range(0, len(pending), 64):
                    batch = pending[i:i+64]
                    prompts = [token.apply_chat_template(
                        [dict(role="user", content=question(m, clean(m)))],
                        tokenize=False, add_generation_prompt=True) for m in batch]
                    replies = llm.generate(prompts, params, use_tqdm=False)
                    for m, reply in zip(batch, replies, strict=True):
                        try:
                            result = json.loads(reply.outputs[0].text)
                        except json.JSONDecodeError:
                            result = {"language": "", "sections": [], "error": "truncated_json"}
                        append(log, dict(id=m["id"], result=result))
                        seen.add(m["id"])
                    progress.update(len(seen), operation="sectioning")
        finally:
            llm.llm_engine.engine_core.shutdown()
    elif not path.exists():
        path.touch()
    assert len(audio) == len(seen)
    progress.update(len(seen), operation="complete")
    save(folder / "sections_done.json", dict(shard=shard, total=len(seen), model=MODEL, utc=utc()))


def merged(num_shards):
    for k in range(num_shards):
        folder = shard_dir(k)
        results = {r["id"]: r["result"] for r in rows(folder / "sections.jsonl")}
        for m in rows(folder / "audio_tags.jsonl"):
            yield m, clean(m), results.pop(m["id"])
        if results:
            raise ValueError(f"orphan section records in shard {k}")


def partition(catalog, num_shards):
    """Deal largest groups first, breaking size ties by language, genre and duration."""
    shards = [[] for _ in range(num_shards)]
    for form in ("short", "full"):
        items = sorted((r for r in catalog if r["form"] == form), key=lambda r: r["source_id"])
        groups = components(items, lambda r: r["artists"])
        sizes = [0] * num_shards
        counts = [Counter() for _ in shards]
        for i, group in enumerate(sorted(groups, key=lambda g: -len(g))):
            features = Counter(f for r in group for f in (
                ("lang", r["language"]), ("genre", r["genre"].casefold()),
                ("duration", sum(r["seconds"] >= t for t in (60, 90, 120, 180, 240))),
                ("lines", sum(r["n_lines"] >= n for n in (10, 18, 28, 36)))))
            def score(k):
                return (sizes[k], sum(counts[k][f] * n for f, n in features.items()),
                        (k - i) % num_shards)
            k = min(range(num_shards), key=score)
            sizes[k] += len(group)
            counts[k].update(features)
            shards[k].extend(group)
    owners = {}
    for k, shard in enumerate(shards):
        for r in shard:
            for artist in r["artists"]:
                assert owners.setdefault(artist, k) == k
    return shards


def curate(num_shards=4, short_target=1200):
    if num_shards <= 0 or short_target < 0:
        raise ValueError("invalid shard count or short target")
    DATA.mkdir(parents=True, exist_ok=True)
    blocked, rejected, accepted, seen = exclusions(), Counter(), [], set()
    for m, lines, result in merged(num_shards):
        try:
            if result.get("error"):
                raise ValueError(result["error"])
            if len(lines) < 4:
                raise ValueError("few_lines")
            x = assemble(m, lines, result)
        except (TypeError, ValueError, KeyError, IndexError) as e:
            rejected[str(e)[:80]] += 1
            continue
        x["source_id"] = str(m.get("source_id", x["source_id"]))
        x["artists"] = list(map(str, x["artists"]))
        if x["source_id"] in seen:
            rejected["duplicate_source"] += 1
            continue
        seen.add(x["source_id"])
        accepted.append(x)
    freq = Counter(a for x in accepted for a in x["artists"])
    catalog, shorts = [], 0
    for x in sorted(accepted, key=lambda r: r["source_id"]):
        blocks = x.pop("blocks")
        seq = short_candidate(blocks)
        if seq and shorts < short_target and all(freq[a] == 1 for a in x["artists"]):
            blocks, x["form"] = seq, "short"
            if sum(len(b[1]) for b in blocks) <= 8 and int(x["bpm"]) < 112:
                # Preserve R4's deterministic tag adjustment, including the source-id mapping.
                value = int(hashlib.md5(x["source_id"].encode()).hexdigest()[:8], 16)
                x["bpm"] = 116 + value % 23
                x["style"] = re.sub(r", [1-9]\d* BPM, ", f", {x['bpm']} BPM, ", x["style"], count=1)
        else:
            x["form"] = "full"
        lyrics = "\n\n".join("[" + name + "]\n" + "\n".join(lines) for name, lines in blocks)
        n = sum(len(b[1]) for b in blocks)
        x.update(lyrics=lyrics, n_lines=n, retention=n / x["cleaned_lines"],
                 structure=" / ".join(b[0] for b in blocks))
        if leaked(x, blocked) or not key(lyrics):
            rejected["leak_or_empty"] += 1
            continue
        assert x["artists"]
        if x["form"] == "short":
            assert 4 <= n <= 10
            shorts += 1
        else:
            assert x["retention"] >= .75
        catalog.append(x)
    if not catalog:
        raise ValueError(f"empty curated catalog, rejected {rejected}")
    shards = partition(catalog, num_shards)
    write_rows(DATA / "curated_catalog.jsonl", catalog)
    stats = []
    for k, shard in enumerate(shards):
        write_rows(shard_dir(k) / "curated_catalog.jsonl", shard)
        stats.append(dict(shard=k, total=len(shard), forms=Counter(x["form"] for x in shard),
                          languages=Counter(x["language"] for x in shard)))
    inspect = sorted(catalog, key=lambda x: (x["form"] != "short", x["n_lines"]))
    size = min(20, len(inspect))
    sample = [inspect[i * len(inspect) // size] for i in range(size)]
    (DATA / "tag_samples.md").write_text("# R5 lyric inspection\n\n" + "\n\n".join(
        f'## {x["id"]} ({x["form"]})\n\n[Tags]\n{x["style"]}\n\n[Lyrics]\n{x["lyrics"]}' for x in sample))
    minimum = min((x["retention"] for x in catalog if x["form"] == "full"), default=None)
    summary = dict(accepted=len(catalog), rejected=rejected, short=shorts, zero_leakage=True,
                   min_full_retention=minimum, min_retention=minimum, shards=stats,
                   n_le8=sum(x["n_lines"] <= 8 for x in catalog),
                   n_9_12=sum(9 <= x["n_lines"] <= 12 for x in catalog))
    save(DATA / "catalog_summary.json", summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    tag = sub.add_parser("section")
    tag.add_argument("--shard", type=int, required=True)
    tag.add_argument("--num-shards", type=int, default=4)
    merge = sub.add_parser("curate")
    merge.add_argument("--num-shards", type=int, default=4)
    merge.add_argument("--short-target", type=int, default=1200)
    args = parser.parse_args()
    if args.command == "section":
        section(args.shard, args.num_shards)
    else:
        curate(args.num_shards, args.short_target)
