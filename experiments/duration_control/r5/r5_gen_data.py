"""Per-GPU generation journals, matched counterfactuals and global component split."""
import argparse
import math
import random
import re
import time
from collections import Counter, defaultdict
from concurrent.futures import FIRST_COMPLETED, wait
from pathlib import Path
from statistics import fmean

from r5_common import (BUCKETS, DATA, SEED, Progress, components, exclusions, leaked, rows,
                       save, shard_dir, utc, write_rows)
from r5_native import configure_shard_env, engine, native
from r2_prompts import key
# The R4 acceptance path is independent of its filesystem layout. screen() runs
# rejection, clock annotation, roundtrip verification and the closing(0) check.
from r4_gen_data import Pool as Journal, option, screen
from r4_guard import SUNG

LIMIT = 1000
POOL2_LIMIT = 900
POOL1_MIN = 920
BANDS = ((30, 60), (60, 90), (90, 120), (120, 180), (180, 240), (240, 300))
QUOTAS = dict(zip(map(str, BUCKETS), (160, 170, 170, 170, 165, 165)))
VALID_LANGUAGES = frozenset({
    "english", "mandarin", "cantonese", "japanese", "korean", "spanish",
    "hokkien", "french", "italian", "german", "portuguese", "hakka",
    "hindi", "thai", "russian", "swedish", "finnish", "indonesian",
    "malay", "polish", "czech", "turkish", "greek", "latin", "hungarian",
    "dutch", "danish", "norwegian", "vietnamese", "arabic", "tagalog",
})


class Pool(Journal):
    """Journal an entire successful pair in one record, including its two IDs."""
    def __init__(self, number, shard, parents=None):
        self.start = time.time()
        self.number, self.shard = number, shard
        self.limit = POOL2_LIMIT if number == 2 else LIMIT
        self.folder = shard_dir(shard)
        self.tried = Counter()
        self.parents = parents or {}
        self.blocked = exclusions()
        self.buckets, self.lang, self.tags, self.rejects, self.used = (Counter() for _ in range(5))
        self.pop = self.attempts = 0
        self.seen, self.paired, self.accepted = set(), set(), []
        self.quotas = QUOTAS if number == 1 else {}
        journal = self.folder / f"raw_pool{number}.jsonl"
        if journal.exists():
            for group in rows(journal):
                for r in group:
                    self.apply(r)
        self.raw = journal.open("a")
        self.view = self.folder / f"pool{number}.jsonl"
        write_rows(self.view, self.accepted)
        self.good = self.view.open("a")
        self.progress = Progress(f"pool{number}", self.limit, "accepted_songs", len(self.accepted),
                                 path=self.folder / "progress.json")
        self.publish("loading")

    @property
    def remaining(self):
        return self.limit-len(self.accepted)

    def apply(self, row):
        super().apply(row)
        self.tried[row["source_id"]] += 1

    def finish(self, allow_partial=False):
        self.raw.close()
        self.good.close()
        if not allow_partial:
            assert not self.remaining
        if self.number == 1:
            assert len(self.accepted) >= POOL1_MIN
            if not allow_partial:
                assert self.buckets == QUOTAS and self.tags == {"full": 850, "concise": 150}
            assert max(self.lang.values()) <= 400 and self.pop <= 350
        else:
            assert len(self.paired) == self.limit // 2
            validate_pairs(self.accepted, self.parents)
        summary = dict(pool=self.number, accepted=len(self.accepted), attempted=self.attempts,
                       rejected=self.rejects, buckets=self.buckets, distinct_sources=len(self.used),
                       languages=self.lang, pop=self.pop, tags=self.tags, matched_pairs=len(self.paired),
                       wall_s=time.time()-self.start, finished=utc())
        save(self.folder / f"pool{self.number}_summary.json", summary)
        self.publish("complete")
        print(summary, flush=True)
        return summary


def last_issued(seen, shard):
    pattern = re.compile(rf"r5s{shard}-native-([0-9]+)")
    return max((int(m[1]) for name in seen if (m := pattern.fullmatch(name))), default=0)


class Candidates:
    """Schedule by lyric length, actual track duration, diversity and underfilled bins."""
    def __init__(self, pool):
        self.pool = pool
        self.issued = last_issued(pool.seen, pool.shard)
        self.items = list(rows(pool.folder / "curated_catalog.jsonl"))
        random.Random(SEED).shuffle(self.items)
        self.tried = pool.tried.copy()
        self.busy = set()
        self.order = {}
        for b, lines in zip(QUOTAS, (5, 8, 12, 21, 34, 46)):
            def score(x):
                s = (abs(math.log(x["n_lines"]/lines)) + .25*abs(math.log(x["seconds"]/int(b)))
                     + .18*x["pop"] + .16*(x["language"] in ("English", "Mandarin"))
                     - .24*(int(b) <= 75 and (x["form"] == "short" or "Verse" not in x["structure"])))
                if b == "45":
                    # Strongly favor short <=8-line upbeat real songs/excerpts for 30-60s
                    s += .6*(x["n_lines"] > 8) + .4*(int(x["bpm"]) < 110) - .3*(x["form"] == "short")
                elif b == "75":
                    s += .35*(x["n_lines"] < 6 or x["n_lines"] > 12) - .15*(x["form"] == "short")
                return s
            self.order[b] = sorted(((score(x), i) for i,x in enumerate(self.items)))

    def next(self, b):
        pool = self.pool
        best, item = math.inf, None
        for cost, i in self.order[b]:
            if cost > best:
                break
            x = self.items[i]
            sid = x["source_id"]
            if sid in self.busy or pool.lang[x["language"]] >= 400 or x["pop"] and pool.pop >= 350:
                continue
            rank = cost + .08*self.tried[sid] + .8*pool.used[sid] + pool.lang[x["language"]]/500
            if b == "45" and x["n_lines"] > 9:
                continue
            if b == "270" and (x["n_lines"] < 28 or x["seconds"] < 200):
                continue
            if rank < best:
                best, item = rank, x
        if item is None:
            return None  # All eligible sources may already be in flight.
        sid = item["source_id"]
        self.busy.add(sid)
        self.tried[sid] += 1
        self.issued += 1
        concise = pool.tags["full"] >= 850 or (pool.tags["concise"] < 150 and self.issued%20 < 3)
        p = {k:item[k] for k in ("source_id","artists","language","lyrics","n_lines","group",
                                 "pop","genre","form","style","structure")}
        if concise:
            p["style"] = ", ".join([p["language"], *([item["vocal"]] if self.issued%2 else []),
                                    p["genre"], f'{item["bpm"]} BPM', item["meter"]])
        return dict(p, id=f"r5s{pool.shard}-native-{self.issued}",
                    seed=SEED + 100000 * (pool.shard + 1) + self.issued,
                    intended_bucket=b, tag_variant="concise" if concise else "full")


def pool1(shard):
    configure_shard_env(shard)
    pool = Pool(1, shard)
    if not pool.remaining:
        return pool.finish()
    stream = Candidates(pool)
    pool.publish("loading_vllm")
    with engine() as (pipe, workers):
        pending = {}
        pool.progress.initial = len(pool.accepted)
        pool.progress.start = time.time()
        while pool.remaining:
            needs = {k: q-pool.buckets[k] for k, q in pool.quotas.items() if q > pool.buckets[k]}
            # Keep the engine saturated; account for requests already in flight.
            # A bounded oversubscription on the last rare bucket prevents a serial tail.
            width = min(20, max(4, 3*pool.remaining))
            assigned = Counter(b for _, b in pending.values())
            open_keys = list(needs)
            while open_keys and len(pending) < width:
                # Deficit-proportional scheduling: always serve the open bucket
                # with the lowest (in-flight / remaining_need) ratio so no tail starves.
                b = min(open_keys, key=lambda k: (assigned[k] / max(1, needs[k]), assigned[k], -needs[k]))
                p = stream.next(b)
                if p is None:
                    open_keys.remove(b)
                    continue
                pending[workers.submit(native, p, pipe)] = (stream.issued, b)
                assigned[b] += 1
            if not pending:
                raise RuntimeError(f"no eligible requests for remaining quotas {needs}")
            pool.publish("generating", batch_size=len(pending), needs=needs)
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            for result in sorted(done, key=pending.get):
                del pending[result]
                row = result.result()
                stream.busy.remove(row["source_id"])
                pool.record(row)
        # No request survives pipe.close(). Preserve all completed attempts.
        for result in pending:
            pool.record(result.result())
    pool.finish()


def finalize_pool1(shard):
    pool = Pool(1, shard)
    return pool.finish(allow_partial=True)


def pool2(shard):
    configure_shard_env(shard)
    import duration_planner as dp
    from r4_decode import symbolic_batch
    parents = {r["id"]:r for r in rows(shard_dir(shard) / "pool1.jsonl")}
    assert len(parents) >= POOL2_LIMIT
    pool = Pool(2, shard, parents)
    if not pool.remaining:
        return pool.finish()
    model = dp.base_model()
    rng = random.Random(SEED+2)
    while pool.remaining:
        pairs = []
        order = list(parents.values())
        rng.shuffle(order)
        for r in order:
            if r["id"] in pool.paired:
                continue
            pair = [option(r, d, pool.seen) for d in ("compressed", "stretched")]
            if all(pair):
                pairs.append(pair)
        if not pairs:
            raise RuntimeError("exhausted matched parents")
        # Batch similar target lengths on each side. Release only complete pairs.
        pairs = sorted(pairs[:pool.remaining//2], key=lambda pair: pair[0]["natural_s"])
        for start in range(0, len(pairs), 20):
            chunk = pairs[start:start+20]
            sides = []
            for side in zip(*chunk):
                batch, generated = list(side), []
                while batch:
                    pool.publish("generating", batch_size=len(batch))
                    result = symbolic_batch(model, batch, "base_guard_v3", pool.progress,
                                            fuse_projections=True)
                    assert 0 < len(result) <= len(batch)
                    for p, score in zip(batch, result):
                        row = {**p, **score}
                        row["rejection"] = screen(row, pool.blocked, parents)
                        generated.append(row)
                    batch = batch[len(result):]
                sides.append(generated)
            for pair in zip(*sides, strict=True):
                if any(x["rejection"] for x in pair):
                    for x in pair:
                        x["rejection"] = x["rejection"] or "rejected_mate"
                pool.commit(pair)
    pool.finish()


# Same vocal line and bar boundaries as r4_eval.audit. Ignore the instrument
# voice, but retain section changes between successive vocal lines.
VOCAL_EVENTS = re.compile(r"^% +([A-Za-z-]+)|^V: Vocal\n(?:(?:M|K):[^\n]+\n)*([^\n]+)", re.M)


def vocal_quality(stripped_abc):
    bars = []
    sung = False
    run = longest = 0
    for event in VOCAL_EVENTS.finditer(stripped_abc):
        section, line = event.groups()
        if section:
            sung = section.casefold().replace("prechorus", "pre-chorus") in SUNG
            run = 0
            continue
        for raw in line.rstrip("|").split("|"):
            bar = raw.strip()
            count = int(bar[1]) if re.fullmatch(r"Z[2-4]", bar) else 1
            if count > 1:
                bars.extend(["Z"] * count)
            else:
                bars.append(bar)
            # Only pitch letters outside quotes count. Durations, ties, x/X
            # and z/Z cannot satisfy this test.
            if sung and not re.search(r"[A-Ga-g]", re.sub(r'"[^"]*"', "", bar)):
                run += count
                longest = max(longest, run)
            else:
                run = 0
    return dict(motif_repetition=(len(bars) - len(set(bars))) / len(bars) if bars else None,
                max_consec_sung_rest=longest)


def filter_pools(items, pool1_only, directions, max_mrep, max_sung_rest):
    allowed = {d.strip() for d in directions.split(",")}
    if not allowed <= {"compressed", "stretched"}:
        raise ValueError(f"invalid Pool 2 directions {directions!r}")
    if max_mrep is not None and not 0 <= max_mrep <= 1:
        raise ValueError("expected motif repetition threshold in [0, 1]")
    if max_sung_rest is not None and max_sung_rest < 0:
        raise ValueError("negative rest threshold")
    counts = dict(pool1_kept=0, pool2_raw=0, pool2_kept=0, pool2_dropped_direction=0,
                  pool2_dropped_mrep=0, pool2_dropped_sung_rest=0)
    pool1, before, after, kept = [], [], [], []
    for r in items:
        quality = vocal_quality(r["stripped_abc"])
        rep = quality["motif_repetition"]
        if r["pool"] == 1:
            counts["pool1_kept"] += 1
            pool1.append(rep)
            kept.append(r)
            continue
        counts["pool2_raw"] += 1
        before.append(rep)
        # Attribute each rejection to exactly one filter in CLI priority order.
        if pool1_only or r["direction"] not in allowed:
            counts["pool2_dropped_direction"] += 1
        elif max_mrep is not None and rep is None:
            raise ValueError(f"missing vocal bars in accepted Pool 2 row {r['id']}")
        elif max_mrep is not None and rep > max_mrep:
            counts["pool2_dropped_mrep"] += 1
        elif max_sung_rest is not None and quality["max_consec_sung_rest"] > max_sung_rest:
            counts["pool2_dropped_sung_rest"] += 1
        else:
            counts["pool2_kept"] += 1
            after.append(rep)
            kept.append(r)

    def mean(values):
        valid = [x for x in values if x is not None]
        return fmean(valid) if valid else None

    counts.update(pool1_mean_mrep=mean(pool1), pool2_mean_mrep_before=mean(before),
                  pool2_mean_mrep_after=mean(after))
    return kept, counts


def validate_pairs(children, parents):
    directions = defaultdict(list)
    for child in children:
        parent = parents[child["parent"]]
        assert child["pool"] == 2 and parent["pool"] == 1
        assert all(child[k] == parent[k] for k in ("source_id", "artists", "lyrics", "style"))
        directions[parent["id"]].append(child["direction"])
    assert all(sorted(pair) == ["compressed", "stretched"] for pair in directions.values())


def merge_inputs(folders):
    """First dataset owns each source, with all its distinct accepted native draws."""
    items, owned, stats = [], set(), []
    for folder in folders:
        parents = {}
        for r in rows(folder / "pool1.jsonl"):
            assert r["pool"] == 1 and r["id"] not in parents
            parents[r["id"]] = r
        children = list(rows(folder / "pool2.jsonl"))
        validate_pairs(children, parents)
        kept = {
            pid: p for pid, p in parents.items()
            if str(p["source_id"]) not in owned and p["language"].strip().lower() in VALID_LANGUAGES
        }
        dropped_bad_lang = sum(
            1 for p in parents.values()
            if str(p["source_id"]) not in owned and p["language"].strip().lower() not in VALID_LANGUAGES
        )
        owned.update(str(p["source_id"]) for p in kept.values())
        paired = [c for c in children if c["parent"] in kept]
        items.extend(kept.values())
        items.extend(paired)
        stats.append(dict(path=str(folder), pool1=len(kept), pool2=len(paired),
                          dropped_parents=len(parents)-len(kept), dropped_children=len(children)-len(paired),
                          dropped_bad_lang_parents=dropped_bad_lang))
    return items, stats


def identities(row):
    yield "song", row["id"]
    if row.get("parent"):
        yield "song", row["parent"]
    yield "source", str(row["source_id"])
    yield "lyrics", key(row["lyrics"])
    for artist in row["artists"]:
        yield "artist", str(artist)
    if row.get("template"):
        yield "template", row["template"]


def split(items, val_size=320, replay_ratio=.35):
    if not 0 < val_size < len(items) or not 0 <= replay_ratio <= 1:
        raise ValueError("invalid validation size or replay ratio")
    groups = components(items, identities)
    rng = random.Random(SEED + 3)
    rng.shuffle(groups)
    # One best balanced subset per reachable size. Descending sizes prevent group reuse.
    empty = (0,) * len(BUCKETS)
    choices = {0: (0, (), empty, empty)}
    targets = tuple(val_size // 6 + int(i < val_size % 6) for i in range(6))
    for i, group in enumerate(groups):
        hist = Counter(str(r["bucket"]) for r in group)
        zero = Counter(str(r["bucket"]) for r in group if r["zero_prefix"])
        add = tuple(hist[str(b)] for b in BUCKETS)
        probes = tuple(zero[str(b)] for b in BUCKETS)
        for n in range(val_size - len(group), -1, -1):
            if n not in choices:
                continue
            size = n + len(group)
            _, subset, prev, covered = choices[n]
            bins = tuple(a+b for a, b in zip(prev, add))
            counts = tuple(a+b for a, b in zip(covered, probes))
            cost = sum((a - t*size/val_size)**2 for a, t in zip(bins, targets))
            cost += (size - sum(bins)) * 10
            cost += sum(max(0, min(5, a)-z) for a, z in zip(bins, counts))
            cost += 10 * sum(z == 0 for z in counts)
            if size not in choices or cost < choices[size][0]:
                choices[size] = (cost, subset + (i,), bins, counts)
    if val_size not in choices:
        raise ValueError(f"cannot form {val_size} validation songs from intact components")
    _, selected, bins, probes = choices[val_size]
    if val_size >= len(BUCKETS) and (not min(bins) or not min(probes)):
        raise ValueError(f"insufficient bucket or zero-prefix coverage {bins=} {probes=}")
    held = set(selected)
    train, val = [], []
    for i, group in enumerate(groups):
        (val if i in held else train).extend(group)
    add_replay(train, replay_ratio, rng)
    rng.shuffle(val)
    return train, val


def add_replay(train, replay_ratio, rng):
    replay = rng.sample([r for r in train if r["pool"] == 1], round(replay_ratio * len(train)))
    train.extend({**r, "id": r["id"] + "-replay", "parent": r["id"], "replay": True}
                 for r in replay)
    rng.shuffle(train)


def fixed_split(items, raw, val_ids_file, replay_ratio):
    """Freeze validation rows and order, removing their whole components from training."""
    val = list(rows(val_ids_file))
    if not val or not 0 <= replay_ratio <= 1:
        raise ValueError("empty validation file or invalid replay ratio")
    def ids(row):
        return {str(row[k]) for k in ("source_id", "id", "parent") if row.get(k) is not None}

    reserved = set()
    for row in val:
        keys = ids(row)
        if not keys:
            raise ValueError("validation entry has no source_id, id or parent")
        reserved.update(keys)
    held = {r["id"] for group in components(raw, identities)
            if any(reserved.intersection(ids(r)) for r in group) for r in group}
    train = [r for r in items if r["id"] not in held]
    # An existing val.jsonl fixes both membership and order, even for Pool 2
    # probes in the Pool 1 ablation. ID-only selectors reserve whole components.
    if not any("stripped_abc" in r for r in val):
        val = [r for r in items if r["id"] in held]
    elif not all("stripped_abc" in r and r.get("id") in held for r in val):
        raise ValueError("incomplete or unknown rows in frozen validation file")
    if not train or not val:
        raise ValueError("validation selectors must leave nonempty training and validation sets")
    add_replay(train, replay_ratio, random.Random(SEED + 3))
    return train, val


def merge_split(num_shards=4, r4_import_dir=None, val_size=320, replay_ratio=.35,
                out_dir=None, pool1_only=False, pool2_max_mrep=None, pool2_max_sung_rest=None,
                pool2_directions="compressed,stretched", val_ids_file=None):
    folders = [shard_dir(k) for k in range(num_shards)]
    if r4_import_dir is not None and Path(r4_import_dir).exists():
        folders.append(Path(r4_import_dir))
    raw, inputs = merge_inputs(folders)
    assert all(not r["replay"] for r in raw)
    items, counts = filter_pools(raw, pool1_only, pool2_directions,
                                 pool2_max_mrep, pool2_max_sung_rest)
    if val_ids_file is None:
        train, val = split(items, val_size, replay_ratio)
    else:
        train, val = fixed_split(items, raw, val_ids_file, replay_ratio)
    assert not {t for r in train for t in identities(r)}.intersection(t for r in val for t in identities(r))
    blocked = exclusions()
    combined = train + val
    assert len({r["id"] for r in combined}) == len(combined)
    assert all(r["roundtrip"] is True and not leaked(r, blocked) for r in combined)
    n_replay = sum(r["replay"] for r in train)
    assert n_replay == round(replay_ratio * (len(train) - n_replay))
    out_dir = Path(out_dir) if out_dir is not None else DATA
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, part in (("train", train), ("val", val)):
        write_rows(out_dir / (name + ".jsonl"), part)
    summary = dict(inputs=inputs, **counts,
                   bad_lang_dropped=sum(x["dropped_bad_lang_parents"] for x in inputs),
                   pool1_only=pool1_only, pool2_directions=pool2_directions,
                   pool2_max_mrep=pool2_max_mrep, pool2_max_sung_rest=pool2_max_sung_rest,
                   val_ids_file=str(val_ids_file) if val_ids_file else None,
                   accepted=len(items), train=len(train), val=len(val), seed=SEED,
                   train_conditioned=len(train)-n_replay, replay=n_replay, replay_ratio=replay_ratio,
                   zero_leakage=True, roundtrip_rate=1., identity_overlap=0,
                   exclusions=dict(artists=205, songs=299, panel=36), label="round(T_abc)",
                   pools=Counter(r["pool"] for r in items), val_buckets=Counter(r["bucket"] for r in val),
                   zero_prefixes=Counter(r["bucket"] for r in val if r["zero_prefix"]),
                   train_buckets=Counter(r["bucket"] for r in train if not r["replay"]),
                   intervals=BANDS, finished=utc())
    save(out_dir / "data_summary.json", summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("pool1", "pool2", "finalize_pool1"):
        sub.add_parser(name).add_argument("--shard", type=int, required=True)
    merge = sub.add_parser("merge_split")
    merge.add_argument("--num-shards", type=int, default=4)
    merge.add_argument("--r4-import-dir", type=Path)
    merge.add_argument("--val-size", type=int, default=320)
    merge.add_argument("--replay-ratio", type=float, default=.35)
    merge.add_argument("--out-dir", type=Path, default=DATA)
    merge.add_argument("--pool1-only", action="store_true")
    merge.add_argument("--pool2-max-mrep", type=float)
    merge.add_argument("--pool2-max-sung-rest", type=int)
    merge.add_argument("--pool2-directions", default="compressed,stretched")
    merge.add_argument("--val-ids-file", type=Path, help="Freeze existing val.jsonl and exclude its components")
    opts = vars(parser.parse_args())
    {"pool1": pool1, "pool2": pool2, "finalize_pool1": finalize_pool1,
     "merge_split": merge_split}[opts.pop("command")](**opts)
