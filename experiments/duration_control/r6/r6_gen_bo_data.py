"""Balanced prompt catalog, frozen Base Bo4→Bo8 sampling and verified RFT split."""
import argparse
import fcntl
import math
import os
import random
import shutil
import time
from collections import Counter, defaultdict, deque
from itertools import groupby
from pathlib import Path
from statistics import fmean, median

from r6_common import (BUCKETS, CLEAN_MIX_SRC, DATA, PROMPTS, SEED, append, bar_density,
                       bo_penalty, norm_lyrics_key, read, rows, save, utc, write_rows)
from r2_prompts import count as line_count
from r4_eval import audit
from r4_gen_data import bucket as duration_bucket
from r4_protocol import annotate_r4_for_training, prompt_ids, tokenizer
from r5_gen_data import vocal_quality
from r6_decode import symbolic_batch_with_nll

SHARDS = DATA / "shards"
CLEAN_BO = DATA / "clean_bo6"
LINE_BOUNDS = {45: (4, 20), 75: (6, 30), 105: (8, 40),
               150: (10, 55), 210: (14, 75), 270: (18, 95)}


def identities(r):
    # Keep the original row ID as well as the new job ID in the exclusion check.
    for k in ("source_id", "id", "parent"):
        if r.get(k) is not None:
            yield "id", str(r[k])
    yield "lyrics", norm_lyrics_key(r["lyrics"])


def exclusions(src_dir, prompts_path):
    val = list(rows(src_dir / "val.jsonl"))
    blocked = {key for r in val + read(prompts_path) for key in identities(r)}
    return val, blocked


def check_leaks(items, blocked):
    overlap = {key for r in items for key in identities(r) if key in blocked}
    if overlap:
        raise ValueError(f"{len(overlap)} held-out identities in R6 data")
    if len({r["id"] for r in items}) != len(items):
        raise ValueError("duplicate output IDs")
    return dict(zero_leakage=True, identity_overlap=len(overlap))


def parents(src_dir, blocked):
    chosen = {}
    for r in rows(src_dir / "train.jsonl"):
        key = str(r["source_id"])
        priority = (r["pool"] != 1, bool(r.get("replay")))
        if key in chosen and priority >= chosen[key][0]:
            continue
        if not blocked.isdisjoint(identities(r)):
            continue
        natural = r.get("natural_bucket", r.get("bucket"))
        if r["pool"] != 1 and r.get("natural_s") is not None:
            natural = duration_bucket(r["natural_s"])
        if natural is None:
            natural = duration_bucket(r["target_s"])
        natural = int(natural)
        if natural not in BUCKETS:
            raise ValueError(f"unknown natural bucket {natural}")
        # Do not inherit ABC, diagnostics or a target from the old generation.
        item = {k: r[k] for k in ("source_id", "style", "lyrics", "language", "genre",
                                 "artists", "group", "form", "structure", "tag_variant") if k in r}
        item.update(parent=r["id"], natural_bucket=natural,
                    n_lines=r["n_lines"] if "n_lines" in r else line_count(r["lyrics"]))
        chosen[key] = priority, item
    return [item for _, item in chosen.values()]


def round_robin(items, rng):
    groups = defaultdict(list)
    for item in items:
        groups[item["language"], item["genre"]].append(item)
    queues = list(groups.values())
    rng.shuffle(queues)
    for queue in queues:
        rng.shuffle(queue)
    active = deque(queues)
    while active:
        queue = active.popleft()
        yield queue.pop()
        if queue:
            active.append(queue)


def prepare_catalog(src_dir=CLEAN_MIX_SRC, out_dir=SHARDS, total_jobs=1800, num_shards=4,
                    prompts_path=PROMPTS):
    src_dir, out_dir = Path(src_dir), Path(out_dir)
    if total_jobs < 1 or num_shards < 1:
        raise ValueError("expected positive job and shard counts")
    _, blocked = exclusions(src_dir, Path(prompts_path))
    pool = parents(src_dir, blocked)
    rng = random.Random(SEED)
    jobs = []
    used = set()
    for i, b in enumerate(BUCKETS):
        size = total_jobs // len(BUCKETS) + int(i < total_jobs % len(BUCKETS))
        lo, hi = LINE_BOUNDS[b]
        for number, quota in ((1, size - round(size / 3)), (2, round(size / 3))):
            eligible = [r for r in pool if abs(BUCKETS.index(r["natural_bucket"]) - i) == number - 1
                        and (number == 1 or lo <= r["n_lines"] <= hi)]
            if len(eligible) < quota:
                raise ValueError(f"bucket {b} pool {number} needs {quota}, found {len(eligible)}")
            for j, r in zip(range(quota), round_robin(eligible, rng)):
                key = str(r["source_id"]), b
                if key in used:
                    raise ValueError(f"duplicate catalog pair {key}")
                used.add(key)
                job_id = f"r6-{b}-p{number}-{j:04d}"
                seed = SEED + 10000 * len(jobs)
                jobs.append(dict(r, id=job_id, job_id=job_id, seed=seed, base_seed=seed,
                                 pool=number, bucket=b, target_s=b))
    parts = [jobs[k::num_shards] for k in range(num_shards)]
    summary = dict(total_jobs=len(jobs), seed=SEED, sources=len(pool), num_shards=num_shards,
                   shard_sizes=list(map(len, parts)), buckets=Counter(p["target_s"] for p in jobs),
                   pool1=sum(p["pool"] == 1 for p in jobs), pool2=sum(p["pool"] == 2 for p in jobs),
                   languages=Counter(p["language"] for p in jobs),
                   top_genres=dict(Counter(p["genre"] for p in jobs).most_common(20)),
                   **check_leaks(jobs, blocked))
    out_dir.mkdir(parents=True, exist_ok=True)
    if any(out_dir.glob("shard_[0-9]*.jsonl")):
        raise FileExistsError("refusing to replace a catalog with existing shard results")
    for k, part in enumerate(parts):
        write_rows(out_dir / f"catalog_shard_{k}.jsonl", sorted(part, key=lambda p: p["target_s"]))
    save(out_dir / "catalog_summary.json", summary)
    return summary


def enrich_candidate(p, row):
    metrics = audit(p, row)
    valid = row["abc_valid"]
    quality = vocal_quality(row["stripped_abc"]) if valid else {}
    bars, sung, pct = bar_density(row["stripped_abc"]) if valid else (0, 0, 0.)
    result = dict(row, **metrics, max_consec_sung_rest=quality.get("max_consec_sung_rest"),
                  vocal_total_bars=bars, vocal_sung_bars=sung, vocal_sung_pct=pct,
                  selected_k=p["k"], selected_seed=p["seed"])
    result["bo_penalty"] = bo_penalty(p, result)
    return result


def valid(r):
    return r.get("abc_valid") and not r.get("truncated") and r.get("T_abc") is not None


def nll_filter(candidates):
    good = [r for r in candidates if valid(r)]
    values = [r["mean_base_nll"] for r in good if r.get("mean_base_nll") is not None
              and math.isfinite(r["mean_base_nll"])]
    limit = min(2.5, 1.35 * median(values)) if values else 2.5
    return [r for r in good if r.get("mean_base_nll") is None or
            (math.isfinite(r["mean_base_nll"]) and r["mean_base_nll"] <= limit)]


def passes(job, r, gold):
    target = job["target_s"]
    nll, sec = r.get("mean_base_nll"), r.get("section_alignment")
    min_sung = .55 if gold else (.50 if target <= 55 else .45)
    return (valid(r) and abs(r["T_abc"] - target) <= (1.5 if gold else 2.5)
            and (r.get("motif_repetition") or 0.) <= (.50 if gold else .58)
            and (r.get("vocal_sung_pct") or 0.) >= min_sung
            and (r.get("max_consec_sung_rest") or 0) <= (2 if gold else 3)
            and (sec is None or sec >= .99)
            and (not gold or (r.get("seen_outro") and (nll is None or nll <= 2.2))))


def verify_roundtrip(job, row, tok):
    annotate_r4_for_training(prompt_ids(job, tok, True), row["stripped_abc"], job["target_s"],
                             tok=tok, vanilla=False, verify=True)


def select(job, candidates, tok):
    """Return a terminal ledger entry, or None to request four more draws."""
    n = len(candidates)
    if n not in (4, 8):
        raise ValueError(f"expected 4 or 8 candidates, got {n}")
    gold = n == 4
    eligible = sorted(nll_filter(candidates), key=lambda r: r["bo_penalty"])
    reason = "no valid inlier"
    # At Bo4 any gold candidate suffices. At Bo8 test only the minimum-penalty inlier.
    for r in (eligible if gold else eligible[:1]):
        if not passes(job, r, gold):
            reason = "quality"
            continue
        try:
            verify_roundtrip(job, r, tok)
        except ValueError as exc:
            reason = f"roundtrip: {exc}"
            continue
        return {**job, **r, "status": "accepted", "roundtrip": True, "replay": False,
                "pass_accepted": 1 if gold else 2, "n_candidates": n}
    if gold:
        return None
    return dict(job_id=job["job_id"], source_id=job["source_id"], target_s=job["target_s"],
                pool=job["pool"], status="rejected", reason=reason, n_candidates=n)


class ShardProgress:
    """Throughput covers this invocation. Counts include previously finished jobs."""

    def __init__(self, k, data_dir, catalog, previous):
        self.path = data_dir / f"shard_{k}_progress.json"
        self.shard_id, self.total = k, len(catalog)
        self.done = set()
        self.by_bucket, self.accepted = Counter(), Counter()
        self.gold = self.attempts = self.tokens = 0
        self.batch = {}
        for r in previous:
            job = catalog.get(r["job_id"])
            if (not job or job["target_s"] != r["target_s"] or job["source_id"] != r["source_id"]
                    or r["job_id"] in self.done):
                raise ValueError(f"journal/catalog mismatch: {r['job_id']}")
            self.record(r)
            self.attempts += r["n_candidates"]
        self.initial, self.prior = len(self.done), self.attempts
        self.start = time.monotonic()
        self.update()

    def record(self, r):
        if r["status"] not in ("accepted", "rejected"):
            raise ValueError("unknown job status")
        self.done.add(r["job_id"])
        self.by_bucket[r["target_s"]] += 1
        if r["status"] == "accepted":
            self.accepted[r["target_s"]] += 1
            self.gold += r["pass_accepted"] == 1

    def update(self, status="running", **batch):
        self.last = time.time()
        self.batch.update(batch)
        elapsed = max(.001, time.monotonic() - self.start)
        n, accepted = len(self.done), sum(self.accepted.values())
        rate = (n - self.initial) / elapsed
        eta = (self.total - n) / rate if rate else (0 if n == self.total else None)
        save(self.path, dict(status=status, stage="data_bo", shard_id=self.shard_id,
                             done_jobs=n, total_jobs=self.total, accepted=accepted,
                             gold_pass1=self.gold, rejected=n - accepted,
                             attempts_candidates=self.attempts, per_bucket_accepted=self.accepted,
                             per_bucket_done=self.by_bucket, elapsed_s=elapsed, eta_s=eta,
                             candidates_per_min=60 * (self.attempts - self.prior) / elapsed,
                             decoded_tokens=self.tokens, utc=utc(), **self.batch))


def run_pass(model, tok, batch, offset, progress, journal):
    """Drain each admitted prefix, even when admission splits one job's seeds."""
    draws = [(job, candidates, dict(job, k=k, seed=job["base_seed"] + 1000 * k))
             for job, candidates in batch for k in range(offset, offset + 4)]
    retry = []
    while draws:
        output = symbolic_batch_with_nll(model, [p for _, _, p in draws], "base_guard_v5",
                                         progress, use_section_guard=True, fuse_projections=True,
                                         track_nll=True)
        if not 0 < len(output) <= len(draws):
            raise RuntimeError("invalid admitted draw count")
        progress.attempts += len(output)
        for (job, candidates, p), row in zip(draws, output):
            candidates.append(enrich_candidate(p, row))
            if len(candidates) == offset + 4:
                record = select(job, candidates, tok)
                if record is None:
                    retry.append((job, candidates))
                else:
                    append(journal, record)
                    progress.record(record)
        del draws[:len(output)]
        progress.update(batch_size=len(output), pass_number=offset // 4 + 1)
    return retry


def generate(model, tok, jobs, batch_jobs, progress, journal):
    # Pool retries across adjacent batches of the same duration to fill Bo8 batches.
    for _, group in groupby(jobs, key=lambda p: p["target_s"]):
        same_length = list(group)
        pending = []
        for i in range(0, len(same_length), batch_jobs):
            first = [(job, []) for job in same_length[i:i+batch_jobs]]
            pending.extend(run_pass(model, tok, first, 0, progress, journal))
            if len(pending) >= batch_jobs:
                run_pass(model, tok, pending[:batch_jobs], 4, progress, journal)
                del pending[:batch_jobs]
        if pending:
            run_pass(model, tok, pending, 4, progress, journal)


def shard(shard_id, num_shards=4, batch_jobs=4, max_jobs=0, data_dir=SHARDS):
    import r5_eval_run as ev

    if not 0 <= shard_id < num_shards or not 1 <= batch_jobs <= 16 or max_jobs < 0:
        raise ValueError("invalid shard, batch (up to 64 sequences), or job limit")
    data_dir = Path(data_dir)
    summary = read(data_dir / "catalog_summary.json")
    catalog = {r["job_id"]: r for r in rows(data_dir / f"catalog_shard_{shard_id}.jsonl")}
    if (num_shards != summary["num_shards"] or
            len(catalog) != summary["shard_sizes"][shard_id]):
        raise ValueError("shard layout differs from catalog")
    path = data_dir / f"shard_{shard_id}.jsonl"
    with path.open("a+") as journal:
        fcntl.flock(journal, fcntl.LOCK_EX | fcntl.LOCK_NB)
        progress = ShardProgress(shard_id, data_dir, catalog, rows(path))
        remaining = [p for key, p in catalog.items() if key not in progress.done]
        try:
            if remaining:
                import torch
                if torch.cuda.device_count() != 1:
                    raise RuntimeError("expected one visible GPU per data worker")
                model = ev.dp.base_model().requires_grad_(False)
                generate(model, tokenizer(), remaining[:max_jobs or None], batch_jobs, progress, journal)
            progress.update(status="ok" if len(progress.done) == len(catalog) else "partial")
        except BaseException:
            progress.update(status="failed")
            raise


def sample_replay(cond, ratio):
    """Replay is a fraction of the final train set. Allocate proportional strata."""
    if not 0 <= ratio < 1:
        raise ValueError("replay ratio must be in [0, 1)")
    n = round(len(cond) * ratio / (1 - ratio))
    if n > len(cond):
        raise ValueError("replay would require duplicate replay IDs")
    rng = random.Random(SEED)
    groups = defaultdict(list)
    for r in cond:
        groups[r["bucket"], r["language"]].append(r)
    # Largest remainders with seeded tie-breaking give exactly n unique replay rows.
    keys = list(groups)
    rng.shuffle(keys)
    sizes = {k: divmod(len(groups[k]) * n, len(cond)) for k in keys}
    keys.sort(key=lambda k: -sizes[k][1])
    extra = n - sum(q for q, _ in sizes.values())
    return [dict(r, replay=True, id=r["id"] + "_replay")
            for i, k in enumerate(keys)
            for r in rng.sample(groups[k], sizes[k][0] + int(i < extra))]


def merge_split(data_dir=SHARDS, out_dir=CLEAN_BO, replay_ratio=.30, num_shards=4,
                src_dir=CLEAN_MIX_SRC, prompts_path=PROMPTS, tok=None):
    data_dir, out_dir, src_dir = map(Path, (data_dir, out_dir, src_dir))
    val, blocked = exclusions(src_dir, Path(prompts_path))
    manifest = data_dir / "catalog_summary.json"
    catalog = read(manifest) if manifest.exists() else None
    if num_shards <= 0 or (catalog and catalog["num_shards"] != num_shards):
        raise ValueError("incorrect shard count")
    done = accepted = 0
    winners = {}
    for k in range(num_shards):
        seen = set()
        for r in rows(data_dir / f"shard_{k}.jsonl"):
            if r["status"] not in ("accepted", "rejected"):
                raise ValueError(f"bad status in shard {k}")
            done += 1
            seen.add(r.get("job_id", r.get("id")))
            if r["status"] == "accepted":
                accepted += 1
                winners.setdefault((str(r["source_id"]), r["target_s"]), r)
        if catalog and len(seen) != catalog["shard_sizes"][k]:
            raise ValueError(f"incomplete shard {k}")
    cond = list(winners.values())
    if not cond:
        raise ValueError("no accepted training examples")
    tok = tok or tokenizer()
    for r in cond:
        verify_roundtrip(r, r, tok)
        r.update(roundtrip=True, replay=False, bucket=r["target_s"])
    replay = sample_replay(cond, replay_ratio)
    train = cond + replay
    checks = check_leaks(train, blocked)
    roundtrip_rate = sum(r["roundtrip"] for r in train) / len(train)
    assert roundtrip_rate == 1.0 and checks["zero_leakage"] and checks["identity_overlap"] == 0
    nll = [r["mean_base_nll"] for r in cond if r.get("mean_base_nll") is not None]
    summary = dict(train=len(train), cond=len(cond), replay=len(replay), val=len(val), seed=SEED,
                   replay_ratio=replay_ratio, done_jobs=done, acceptance_rate=accepted / done,
                   pool1=sum(r["pool"] == 1 for r in cond), pool2=sum(r["pool"] == 2 for r in cond),
                   gold_pass1=sum(r["pass_accepted"] == 1 for r in cond),
                   mean_mrep=fmean(r["motif_repetition"] for r in cond),
                   mean_vocal_sung_pct=fmean(r["vocal_sung_pct"] for r in cond),
                   mean_base_nll=fmean(nll) if nll else None,
                   buckets=Counter(r["bucket"] for r in cond),
                   languages=Counter(r["language"] for r in cond),
                   roundtrip_rate=roundtrip_rate, **checks)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_rows(out_dir / "train.jsonl", train)
    tmp = out_dir / f".val.{os.getpid()}.tmp"
    shutil.copyfile(src_dir / "val.jsonl", tmp)
    tmp.replace(out_dir / "val.jsonl")
    save(out_dir / "data_summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    prepare = commands.add_parser("prepare_catalog")
    prepare.set_defaults(func=prepare_catalog)
    prepare.add_argument("--src-dir", type=Path, default=CLEAN_MIX_SRC)
    prepare.add_argument("--out-dir", type=Path, default=SHARDS)
    prepare.add_argument("--total-jobs", type=int, default=1800)
    worker = commands.add_parser("shard")
    worker.set_defaults(func=shard)
    worker.add_argument("--shard-id", type=int, required=True)
    worker.add_argument("--batch-jobs", type=int, default=4)
    worker.add_argument("--max-jobs", type=int, default=0)
    merge = commands.add_parser("merge_split")
    merge.set_defaults(func=merge_split)
    merge.add_argument("--src-dir", type=Path, default=CLEAN_MIX_SRC)
    merge.add_argument("--out-dir", type=Path, default=CLEAN_BO)
    merge.add_argument("--replay-ratio", type=float, default=.30,
                       help="fraction of the final training rows to use for replay")
    for cmd in (prepare, worker, merge):
        cmd.add_argument("--num-shards", type=int, default=4)
    for cmd in (worker, merge):
        cmd.add_argument("--data-dir", type=Path, default=SHARDS)
    for cmd in (prepare, merge):
        cmd.add_argument("--prompts-path", type=Path, default=PROMPTS)
    args = vars(parser.parse_args())
    func = args.pop("func")
    result = func(**args)
    if result:
        print(utc(), result, flush=True)


if __name__ == "__main__":
    main()
