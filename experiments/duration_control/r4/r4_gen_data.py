"""Native generation, linked counterfactuals and component-disjoint hindsight data."""
import random
import math
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import FIRST_COMPLETED, wait


from r4_common import (BUCKETS, CHECKS, DATA, OUT, exclusions, leaked, SEED, Progress, append,
                       read, rows, save, utc, write_rows)
from r4_filters import rejection
from r2_prompts import key
from r4_protocol import annotate_r4_for_training, prompt_ids, tokenizer
from r4_guard import closing

LIMIT = 1000
BANDS = ((30, 60), (60, 90), (90, 120), (120, 180), (180, 240), (240, 300))
QUOTAS = dict(zip(map(str, BUCKETS), (160, 170, 170, 170, 165, 165)))


def bucket(t):
    for center, (lo, hi) in zip(BUCKETS, BANDS):
        if lo <= t < hi or t == hi == 300:
            return str(center)
    return "overflow" if t > 300 else "underflow"


def admissible(r, source):
    t, alt = source["T_abc"], r["requested_s"]
    low, high = (.65, .80) if alt < t else (1.20, 1.35)
    return (35 <= alt <= 280 and abs(alt-t) >= 15 and r["natural_s"] == t
            and max(35, min(280, round(t*low))) <= alt <= max(35, min(280, round(t*high)))
            and all(source[k] == r[k] for k in ("style", "lyrics", "source_id", "artists")))


def screen(r, exclusions, parents):
    why = rejection(r)
    if why or r.get("truncated"):
        return why or "truncated"
    if leaked(r, exclusions):
        return "leakage"
    if r["pool"] == 2:
        if r["parent"] not in parents or not admissible(r, parents[r["parent"]]):
            return "unmatched"
        r["direction"] = "compressed" if r["requested_s"] < r["natural_s"] else "stretched"
    r.update(target_s=round(r["T_abc"]), bucket=bucket(r["T_abc"]), replay=False)
    tok = tokenizer()
    try:
        ids, first, weights, types, kl = annotate_r4_for_training(
            prompt_ids(r, tok), r["stripped_abc"], r["target_s"], tok=tok)
    except (ValueError, OverflowError) as e:
        r["annotation_error"] = str(e)
        return "roundtrip"
    end = tok.encode(closing(0))
    r.update(roundtrip=True, zero_prefix=ids[-len(end)-1:-1] == end,
             sequence_tokens=len(ids), weighted_tokens=sum(k != 0 for k in types))
    return None


class Pool:
    """Journal an entire successful pair in one record, including its two IDs."""
    def __init__(self, number, parents=None):
        self.start = time.time()
        self.number = number
        self.parents = parents or {}
        self.blocked = exclusions()
        self.buckets, self.lang, self.tags, self.rejects, self.used = (Counter() for _ in range(5))
        self.pop = self.attempts = 0
        self.seen, self.paired, self.accepted = set(), set(), []
        self.quotas = QUOTAS if number == 1 else {}
        journal = DATA/f"raw_pool{number}.jsonl"
        if journal.exists():
            for group in rows(journal):
                for r in group:
                    self.apply(r)
        self.raw = journal.open("a")
        self.view = DATA/f"pool{number}.jsonl"
        write_rows(self.view, self.accepted)
        self.good = self.view.open("a")
        self.progress = Progress(f"pool{number}", LIMIT, "accepted_songs", len(self.accepted))
        self.publish("loading")

    @property
    def remaining(self):
        return LIMIT-len(self.accepted)

    def apply(self, r):
        assert r["id"] not in self.seen
        self.seen.add(r["id"])
        self.attempts += 1
        if r["rejection"]:
            self.rejects[r["rejection"]] += 1
            return
        self.buckets[r["bucket"]] += 1
        self.lang[r["language"]] += 1
        self.pop += int(r["pop"])
        self.tags[r["tag_variant"]] += 1
        self.used[r["source_id"]] += 1
        self.accepted.append({k: v for k, v in r.items() if k != "raw_abc"})
        if self.number == 2:
            self.paired.add(r["parent"])

    def commit(self, group):
        append(self.raw, group)
        for r in group:
            self.apply(r)
            if not r["rejection"]:
                append(self.good, self.accepted[-1])
        self.publish("generating", last_id=r["id"], last_rejection=r["rejection"])

    def record(self, r):
        why = screen(r, self.blocked, self.parents)
        if not why:
            if self.buckets[r["bucket"]] >= self.quotas.get(r["bucket"], 0):
                why = "bucket_full_or_outside"
            elif self.lang[r["language"]] >= 400 or (r["pop"] and self.pop >= 350):
                why = "diversity_cap"
            elif self.tags[r["tag_variant"]] >= {"full":850, "concise":150}[r["tag_variant"]]:
                why = "tag_quota"
        self.progress.tokens += r["tokens"]
        self.commit([dict(r, rejection=why)])

    def publish(self, operation, **stats):
        self.progress.update(len(self.accepted), operation=operation, accepted=len(self.accepted),
                             attempts=self.attempts, rejected=dict(self.rejects), buckets=dict(self.buckets),
                             quotas=self.quotas, matched_pairs=len(self.paired), **stats)

    def finish(self):
        self.raw.close()
        self.good.close()
        assert not self.remaining
        if self.number == 1:
            assert self.buckets == QUOTAS and self.tags["concise"] == 150
            assert max(self.lang.values()) <= 400 and self.pop <= 350
        else:
            assert len(self.paired) == 500
        summary = dict(pool=self.number, accepted=len(self.accepted), attempted=self.attempts,
                       rejected=self.rejects, buckets=self.buckets, distinct_sources=len(self.used),
                       languages=self.lang, pop=self.pop, tags=self.tags, matched_pairs=len(self.paired),
                       wall_s=time.time()-self.start, finished=utc())
        save(DATA/f"pool{self.number}_summary.json", summary)
        self.publish("complete")
        print(summary, flush=True)


class Candidates:
    """Schedule by lyric length, actual track duration, diversity and underfilled bins."""
    def __init__(self, pool):
        self.pool = pool
        self.issued = max(
            [pool.attempts]
            + [int(s.split("-")[-1]) for s in pool.seen if s.startswith("native-") and s.split("-")[-1].isdigit()]
        )
        self.items = list(rows(DATA/"curated_catalog.jsonl"))
        random.Random(SEED).shuffle(self.items)
        self.tried = Counter()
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
            # Fallback without strict length filter if a bucket's curated pool is exhausted
            for cost, i in self.order[b]:
                x = self.items[i]
                sid = x["source_id"]
                if sid in self.busy or pool.lang[x["language"]] >= 400 or x["pop"] and pool.pop >= 350:
                    continue
                rank = cost + .08*self.tried[sid] + .8*pool.used[sid] + pool.lang[x["language"]]/500
                if rank < best:
                    best, item = rank, x
        if item is None:
            raise RuntimeError("no eligible real requests")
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
        return dict(p, id=f"native-{self.issued}", seed=SEED+30000+self.issued,
                    intended_bucket=b, tag_variant="concise" if concise else "full")


def pool1():
    from r4_native import engine, native
    pool = Pool(1)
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
            lead = next(iter(needs))
            # Keep the engine saturated; account for requests already in flight.
            # A bounded oversubscription on the last rare bucket prevents a serial tail.
            width = min(20, max(4, 3*pool.remaining))
            assigned = Counter(b for _, b in pending.values())
            open_keys = list(needs)
            while len(pending) < width:
                # Deficit-proportional scheduling: always serve the open bucket
                # with the lowest (in-flight / remaining_need) ratio so no tail starves.
                b = min(open_keys, key=lambda k: (assigned[k] / max(1, needs[k]), assigned[k], -needs[k]))
                p = stream.next(b)
                pending[workers.submit(native, p, pipe)] = (stream.issued, b)
                assigned[b] += 1
            pool.publish("generating", batch_size=width, priority_bucket=lead)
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


def option(r, direction, seen):
    t = r["T_abc"]
    # Exhaust a direction's distinct integer targets before abandoning its mate.
    for k in (28, 32, 24, 35, 20, 30, 26, 33, 22, 34, 21, 31, 23, 29, 25, 27):
        ratio = 1 + (-k if direction == "compressed" else k)/100
        target = max(35, min(280, round(t*ratio)))
        name = f'{r["id"]}-alt-{target}'
        if (target < t) != (direction == "compressed") or name in seen or abs(target-t) < 15:
            continue
        p = {k: r[k] for k in ("source_id", "artists", "style", "lyrics", "n_lines",
                               "language", "group", "seed", "genre", "form", "tag_variant", "structure", "pop") if k in r}
        return {**p, "id": name, "parent": r["id"], "natural_s": t, "direction": direction,
                "pool": 2, "target_s": target, "requested_s": target}


def pool2():
    import duration_planner as dp
    from r4_decode import symbolic_batch
    parents = {r["id"]:r for r in rows(DATA/"pool1.jsonl")}
    assert len(parents) == LIMIT
    pool = Pool(2, parents)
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
                    result = symbolic_batch(model, batch, "base_guard_v3", pool.progress)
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


def identities(r):
    result = ["artist:"+a for a in r["artists"]]
    if r.get("template"):
        result.append("template:"+r["template"])
    return result + ["source:"+r["source_id"], "lyrics:"+key(r["lyrics"]),
                     "prompt:"+r.get("parent", r["id"])]


def components(items):
    parent = {}

    def root(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for r in items:
        ids = identities(r)
        for x in ids[1:]:
            parent[root(x)] = root(ids[0])
    groups = defaultdict(list)
    for r in items:
        groups[root(identities(r)[0])].append(r)
    return groups


def split(items):
    groups = components(items)
    rng = random.Random(SEED+3)
    keys = sorted(groups)
    rng.shuffle(keys)
    # Subset sum retains one balanced solution for every reachable size. Score
    # both duration coverage and usable zero-clock prefixes, favoring short songs.
    targets = (28, 28, 26, 26, 26, 26)
    choices = {0: (0, (), (0,)*6, (0,)*6)}
    for k in keys:
        group = groups[k]
        hist = Counter(r["bucket"] for r in group)
        zero = Counter(r["bucket"] for r in group if r["zero_prefix"])
        for n, (_, subset, prev, probes) in sorted(choices.items(), reverse=True):
            size = n + len(group)
            if size > 160:
                continue
            bins = tuple(a+hist[str(b)] for a, b in zip(prev, BUCKETS))
            counts = tuple(a+zero[str(b)] for a, b in zip(probes, BUCKETS))
            cost = sum((a-t*size/160)**2 for a, t in zip(bins, targets))
            cost += (size-sum(bins))*10 + sum(max(0, min(5, a)-z) for a, z in zip(bins, counts))
            if size not in choices or cost < choices[size][0]:
                choices[size] = (cost, subset+(k,), bins, counts)
    _, selected, bins, probes = choices[160]
    assert min(bins) and min(probes)
    held = set(selected)
    train, val = [], []
    for k in keys:
        (val if k in held else train).extend(groups[k])
    replay = rng.sample([r for r in train if r["pool"] == 1], round(.45*len(train)))
    train += [{**r, "id": r["id"]+"-replay", "replay": True, "parent": r["id"]} for r in replay]
    rng.shuffle(train)
    rng.shuffle(val)
    return train, val


def finalize():
    progress = Progress("split", 2000)
    items = [r for i in (1, 2) for r in rows(DATA/f"pool{i}.jsonl")]
    assert len(items) == len({r["id"] for r in items}) == 2000
    train, val = split(items)
    excluded = exclusions()
    assert not {a for r in train for a in identities(r)} & {a for r in val for a in identities(r)}
    zero_leakage = not any(leaked(r, excluded) for r in items)
    assert zero_leakage and all(r["roundtrip"] for r in items)
    assert all(r["group"] == "qq" for r in items) and sum(r["replay"] for r in train) == 828
    assert len(train) == 2668 and len(val) == 160
    for name, part in (("train", train), ("val", val)):
        write_rows(DATA/(name+".jsonl"), part)
    summary = dict(pools=[read(DATA/f"pool{i}_summary.json") for i in (1, 2)],
                   accepted=len(items), train=len(train), val=len(val), seed=SEED,
                   train_conditioned=sum(not r["replay"] for r in train),
                   replay=sum(r["replay"] for r in train), zero_leakage=zero_leakage,
                   exclusions=dict(artists=205, songs=299, panel=36), tags="original requested", label="round(T_abc)",
                   synthetic_rich=0, roundtrip_rate=1., identity_overlap=0,
                   diversity={k:Counter(r[k] for r in items) for k in ("language", "genre", "bucket",
                                                                     "structure", "form", "tag_variant")}, val_buckets=Counter(r["bucket"] for r in val),
                   zero_prefixes=Counter(r["bucket"] for r in val if r["zero_prefix"]),
                   train_buckets=Counter(r["bucket"] for r in train if not r["replay"]),
                   intervals=BANDS, producer="YuE2-3B vllm + BatchGraphAR Base-Guard-v3",
                   finished=utc())
    save(DATA/"data_summary.json", summary)
    save(OUT/"data_summary.json", summary)
    progress.update(len(items), operation="complete")


if __name__ == "__main__":
    {"pool1": pool1, "pool2": pool2, "split": finalize}[sys.argv[1]]()
