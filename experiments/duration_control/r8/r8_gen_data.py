"""R8 4-GPU data generator: Pool A (nat_clean Bo2) + Pool B (Guard-v7 Bo4 counterfactuals)."""
import argparse
import fcntl
import math
import random
import time
from collections import Counter, defaultdict
from itertools import groupby
from pathlib import Path
from statistics import median

from r8_common import (
    BUCKETS,
    CLEAN_MIX_SRC,
    PROMPTS,
    SEED,
    SHARDS,
    append,
    bar_density,
    has_consec_interlude,
    has_midsong_intro,
    is_natural_end,
    leading_intro_bars,
    missing_sung_sections,
    note_syl_ratio,
    read,
    rows,
    save,
    utc,
    write_rows,
)
from r4_eval import audit
from r4_gen_data import bucket as duration_bucket
from r5_gen_data import vocal_quality
from r6_gen_bo_data import LINE_BOUNDS, check_leaks, exclusions, parents, round_robin
from r8_decode import symbolic_batch_v8
from r8_train_lora import DEFAULT_WEIGHTS, annotate_r8

MREP_MAX = 0.45
SUNG_MIN = 0.58
REST_MAX = 2
SEC_MIN = 0.99
RATIO_MIN = 0.65
RATIO_MAX = 2.2
SHORT_INTRO_CAPS = ((55, 4), (90, 6))


def prepare_catalog(
    src_dir=CLEAN_MIX_SRC,
    out_dir=SHARDS,
    nat_jobs=1600,
    bo_jobs=1800,
    num_shards=4,
    prompts_path=PROMPTS,
):
    src_dir, out_dir = Path(src_dir), Path(out_dir)
    if num_shards < 1 or nat_jobs < 0 or bo_jobs < 0 or (nat_jobs + bo_jobs) < 1:
        raise ValueError("invalid catalog counts")
    _, blocked = exclusions(src_dir, Path(prompts_path))
    pool = parents(src_dir, blocked)
    rng = random.Random(SEED)
    jobs = []

    # Pool A: nat_clean (Bo2) balanced across natural buckets, languages & genres.
    if nat_jobs > 0:
        by_b = {b: [r for r in pool if r["natural_bucket"] == b] for b in BUCKETS}
        iters = {b: round_robin(by_b[b], rng) for b in BUCKETS}
        picked_nat = []
        idx = 0
        while len(picked_nat) < nat_jobs:
            added = False
            for b in BUCKETS:
                if len(picked_nat) >= nat_jobs:
                    break
                try:
                    r = next(iters[b])
                    picked_nat.append((b, r))
                    added = True
                except StopIteration:
                    continue
            if not added:
                break
            idx += 1
        for j, (b, r) in enumerate(picked_nat):
            job_id = f"r8-nat-{b}-{j:04d}"
            seed = SEED + 10000 * len(jobs)
            jobs.append(
                dict(
                    r,
                    id=job_id,
                    job_id=job_id,
                    seed=seed,
                    base_seed=seed,
                    kind="nat",
                    mode="nat_clean",
                    n_draws=2,
                    pool=1,
                    bucket=b,
                    target_s=b,
                )
            )

    # Pool B: Guard-v7 Bo4 (balanced across 6 buckets; 50% natural + 50% counterfactual).
    if bo_jobs > 0:
        used_bo = set()
        seen_src = {str(j["source_id"]) for j in jobs}
        for i, b in enumerate(BUCKETS):
            size = bo_jobs // len(BUCKETS) + int(i < bo_jobs % len(BUCKETS))
            lo, hi = LINE_BOUNDS[b]
            q_nat = size - size // 2
            q_cf = size // 2
            for pnum, quota in ((1, q_nat), (2, q_cf)):
                eligible = [
                    r
                    for r in pool
                    if abs(BUCKETS.index(r["natural_bucket"]) - i) == pnum - 1
                    and (pnum == 1 or lo <= r["n_lines"] <= hi)
                    and (str(r["source_id"]), b) not in used_bo
                ]
                if pnum == 2:
                    # Prefer songs already seen in another bucket to maximize counterfactual pairs.
                    reuse = [r for r in eligible if str(r["source_id"]) in seen_src]
                    fresh = [r for r in eligible if str(r["source_id"]) not in seen_src]
                    ordered = list(round_robin(reuse, rng)) + list(round_robin(fresh, rng))
                else:
                    ordered = list(round_robin(eligible, rng))
                picked = ordered[:quota]
                for j, r in enumerate(picked):
                    sid = str(r["source_id"])
                    used_bo.add((sid, b))
                    seen_src.add(sid)
                    job_id = f"r8-bo4-{b}-p{pnum}-{j:04d}"
                    seed = SEED + 10000 * len(jobs)
                    jobs.append(
                        dict(
                            r,
                            id=job_id,
                            job_id=job_id,
                            seed=seed,
                            base_seed=seed,
                            kind="bo4",
                            mode="base_guard_v7",
                            n_draws=4,
                            pool=pnum,
                            bucket=b,
                            target_s=b,
                        )
                    )

    # Interleave per shard and sort by (kind, target_s) for homogeneous CUDA-graph batches.
    parts = [jobs[k::num_shards] for k in range(num_shards)]
    summary = dict(
        utc=utc(),
        total_jobs=len(jobs),
        nat_jobs=sum(j["kind"] == "nat" for j in jobs),
        bo_jobs=sum(j["kind"] == "bo4" for j in jobs),
        seed=SEED,
        sources=len(pool),
        num_shards=num_shards,
        shard_sizes=[len(p) for p in parts],
        buckets=dict(Counter(j["bucket"] for j in jobs)),
        languages=dict(Counter(j.get("language", "unknown") for j in jobs)),
        **check_leaks(jobs, blocked),
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    if any(out_dir.glob("shard_[0-9]*.jsonl")):
        raise FileExistsError("refusing to replace a catalog with existing shard results")
    for k, part in enumerate(parts):
        part_sorted = sorted(part, key=lambda x: (0 if x["kind"] == "nat" else 1, x["target_s"]))
        write_rows(out_dir / f"catalog_shard_{k}.jsonl", part_sorted)
    save(out_dir / "catalog_summary.json", summary)
    return summary


def enrich_candidate_v8(p, row):
    metrics = audit(p, row)
    valid = bool(row.get("abc_valid"))
    abc = row.get("stripped_abc") or ""
    quality = vocal_quality(abc) if valid else {}
    bars, sung, pct = bar_density(abc) if valid else (0, 0, 0.0)
    ib = leading_intro_bars(abc) if valid else 0
    rat = note_syl_ratio(p.get("lyrics") or "", abc) if valid else 0.0
    out = dict(
        row,
        **metrics,
        max_consec_sung_rest=quality.get("max_consec_sung_rest"),
        vocal_total_bars=bars,
        vocal_sung_bars=sung,
        vocal_sung_pct=pct,
        intro_bars=ib,
        note_syl_ratio=round(rat, 3),
        has_midsong_intro=has_midsong_intro(abc) if valid else False,
        has_consec_interlude=has_consec_interlude(abc) if valid else False,
        missing_sung_sections=missing_sung_sections(p.get("lyrics") or "", abc) if valid else True,
        natural_end=is_natural_end(row),
        selected_k=p["k"],
        selected_seed=p["seed"],
    )
    return out


def passes_v8(job, r):
    if not r.get("abc_valid") or r.get("truncated") or r.get("T_abc") is None:
        return False
    abc = r.get("stripped_abc") or ""
    if r.get("has_midsong_intro") or r.get("has_consec_interlude") or r.get("missing_sung_sections"):
        return False
    if "% outro" not in abc.lower():
        return False
    if r.get("meter_switches", 0) or r.get("terminal_empty_bars", 0) > 1 or r.get("silence", 0):
        return False
    sec = r.get("section_alignment")
    if sec is not None and sec < SEC_MIN:
        return False
    if (r.get("motif_repetition") or 0.0) > MREP_MAX:
        return False
    if (r.get("vocal_sung_pct") or 0.0) < SUNG_MIN:
        return False
    if (r.get("max_consec_sung_rest") or 0) > REST_MAX:
        return False
    if not (RATIO_MIN <= (r.get("note_syl_ratio") or 0.0) <= RATIO_MAX):
        return False
    if job["kind"] == "nat":
        if not r.get("natural_end"):
            return False
        t = float(r["T_abc"])
        if not (35.0 <= t <= 300.0):
            return False
        b = int(duration_bucket(t))
    else:
        if abs(float(r["T_abc"]) - float(job["target_s"])) > 2.0:
            return False
        b = int(job["bucket"])
    ib = r.get("intro_bars", 0)
    for max_b, cap in SHORT_INTRO_CAPS:
        if b <= max_b and ib > cap:
            return False
    return True


def score_cand_v8(job, r):
    mrep = float(r.get("motif_repetition") or 0.0)
    sung = float(r.get("vocal_sung_pct") or 0.0)
    nll = r.get("mean_base_nll")
    nll_v = float(nll) if (nll is not None and math.isfinite(nll)) else 0.3
    if job["kind"] == "nat":
        return mrep * 10.0 - sung * 3.0 + nll_v * 0.4
    err_s = abs(float(r["T_abc"]) - float(job["target_s"]))
    nat_bonus = 2.0 if r.get("natural_end") else 0.0
    return err_s * 1.5 + mrep * 15.0 + max(0.0, 0.70 - sung) * 15.0 + nll_v * 0.5 - nat_bonus


def select_v8(job, candidates):
    good = [r for r in candidates if passes_v8(job, r)]
    if job["kind"] == "bo4" and good:
        nlls = [r["mean_base_nll"] for r in good if r.get("mean_base_nll") is not None and math.isfinite(r["mean_base_nll"])]
        if nlls:
            lim = min(2.4, 1.35 * median(nlls))
            inliers = [r for r in good if r.get("mean_base_nll") is None or r["mean_base_nll"] <= lim]
            if inliers:
                good = inliers
    if not good:
        return dict(
            job_id=job["job_id"],
            source_id=job["source_id"],
            kind=job["kind"],
            target_s=job["target_s"],
            bucket=job["bucket"],
            pool=job["pool"],
            status="rejected",
            reason="quality",
            n_candidates=len(candidates),
        )
    weights = tuple(map(float, DEFAULT_WEIGHTS.split(",")))
    for r in sorted(good, key=lambda x: score_cand_v8(job, x)):
        tgt = int(round(float(r["T_abc"]))) if job["kind"] == "nat" else int(job["target_s"])
        bkt = int(duration_bucket(tgt)) if job["kind"] == "nat" else int(job["bucket"])
        rec = {
            **job,
            **r,
            "target_s": tgt,
            "bucket": bkt,
            "status": "accepted",
            "roundtrip": True,
            "replay": False,
            "n_candidates": len(candidates),
        }
        try:
            annotate_r8(rec, weights, 0.0, 1.0, replay=False)
        except (ValueError, AssertionError):
            continue
        return rec
    return dict(
        job_id=job["job_id"],
        source_id=job["source_id"],
        kind=job["kind"],
        target_s=job["target_s"],
        bucket=job["bucket"],
        pool=job["pool"],
        status="rejected",
        reason="roundtrip",
        n_candidates=len(candidates),
    )


class ShardProgressV8:
    def __init__(self, k, data_dir, catalog, previous):
        self.path = data_dir / f"shard_{k}_progress.json"
        self.shard_id = k
        self.total = len(catalog)
        self.done = set()
        self.by_bucket = Counter()
        self.accepted = Counter()
        self.by_kind = Counter()
        self.attempts = 0
        self.tokens = 0
        self.batch = {}
        for r in previous:
            self.record(r)
            self.attempts += int(r.get("n_candidates", 0))
        self.initial = len(self.done)
        self.prior = self.attempts
        self.start = time.monotonic()
        self.update()

    def record(self, r):
        if r["status"] not in ("accepted", "rejected"):
            raise ValueError("unknown job status")
        self.done.add(r["job_id"])
        b = int(r["bucket"])
        self.by_bucket[b] += 1
        if r["status"] == "accepted":
            self.accepted[b] += 1
            self.by_kind[r.get("kind", "?")] += 1

    def update(self, status="running", **batch):
        self.last = time.time()
        self.batch.update(batch)
        elapsed = max(0.001, time.monotonic() - self.start)
        n = len(self.done)
        acc = sum(self.accepted.values())
        rate = (n - self.initial) / elapsed
        eta = (self.total - n) / rate if rate > 0 else (0 if n == self.total else None)
        save(
            self.path,
            dict(
                status=status,
                stage="data_v8",
                shard_id=self.shard_id,
                done_jobs=n,
                total_jobs=self.total,
                accepted=acc,
                accepted_by_kind=dict(self.by_kind),
                rejected=n - acc,
                attempts_candidates=self.attempts,
                per_bucket_accepted={str(k): v for k, v in self.accepted.items()},
                per_bucket_done={str(k): v for k, v in self.by_bucket.items()},
                elapsed_s=elapsed,
                eta_s=eta,
                candidates_per_min=60.0 * (self.attempts - self.prior) / elapsed,
                decoded_tokens=self.tokens,
                utc=utc(),
                **self.batch,
            ),
        )


def run_group(model, jobs, batch_jobs, progress, journal):
    for (kind, tgt), group in groupby(jobs, key=lambda p: (p["kind"], p["target_s"])):
        same = list(group)
        mode = same[0]["mode"]
        n_draws = same[0]["n_draws"]
        for i in range(0, len(same), batch_jobs):
            chunk = same[i:i + batch_jobs]
            cands = {j["job_id"]: [] for j in chunk}
            draws = [(j, dict(j, k=k, seed=j["base_seed"] + 1000 * k)) for j in chunk for k in range(n_draws)]
            while draws:
                output = symbolic_batch_v8(
                    model,
                    [p for _, p in draws],
                    mode,
                    progress,
                    use_section_guard=True,
                    fuse_projections=True,
                    track_nll=True,
                )
                if not 0 < len(output) <= len(draws):
                    raise RuntimeError("invalid admitted draw count")
                progress.attempts += len(output)
                for (j, p), row in zip(draws, output):
                    jid = j["job_id"]
                    cands[jid].append(enrich_candidate_v8(p, row))
                    if len(cands[jid]) == n_draws:
                        rec = select_v8(j, cands[jid])
                        append(journal, rec)
                        progress.record(rec)
                del draws[:len(output)]
                progress.update(batch_size=len(output), kind=kind, target_s=tgt)


def shard(shard_id, num_shards=4, nat_batch_jobs=10, bo_batch_jobs=6, data_dir=SHARDS):
    import r5_eval_run as ev

    data_dir = Path(data_dir)
    summary = read(data_dir / "catalog_summary.json")
    catalog = {r["job_id"]: r for r in rows(data_dir / f"catalog_shard_{shard_id}.jsonl")}
    if num_shards != summary["num_shards"] or len(catalog) != summary["shard_sizes"][shard_id]:
        raise ValueError("shard layout differs from catalog")
    path = data_dir / f"shard_{shard_id}.jsonl"
    with path.open("a+") as journal:
        fcntl.flock(journal, fcntl.LOCK_EX | fcntl.LOCK_NB)
        progress = ShardProgressV8(shard_id, data_dir, catalog, rows(path))
        remaining = [p for key, p in catalog.items() if key not in progress.done]
        nat_rem = [p for p in remaining if p["kind"] == "nat"]
        bo_rem = [p for p in remaining if p["kind"] == "bo4"]
        try:
            if remaining:
                import torch

                if torch.cuda.device_count() != 1:
                    raise RuntimeError("expected one visible GPU per data worker")
                model = ev.dp.base_model().requires_grad_(False)
                if nat_rem:
                    run_group(model, nat_rem, nat_batch_jobs, progress, journal)
                if bo_rem:
                    run_group(model, bo_rem, bo_batch_jobs, progress, journal)
            progress.update(status="ok" if len(progress.done) == len(catalog) else "partial")
        except BaseException:
            progress.update(status="failed")
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True)
    prep = sub.add_parser("prepare_catalog")
    prep.set_defaults(func=prepare_catalog)
    prep.add_argument("--src-dir", type=Path, default=CLEAN_MIX_SRC)
    prep.add_argument("--out-dir", type=Path, default=SHARDS)
    prep.add_argument("--nat-jobs", type=int, default=1600)
    prep.add_argument("--bo-jobs", type=int, default=1800)
    prep.add_argument("--num-shards", type=int, default=4)
    prep.add_argument("--prompts-path", type=Path, default=PROMPTS)

    wrk = sub.add_parser("shard")
    wrk.set_defaults(func=shard)
    wrk.add_argument("--shard-id", type=int, required=True)
    wrk.add_argument("--num-shards", type=int, default=4)
    wrk.add_argument("--nat-batch-jobs", type=int, default=10)
    wrk.add_argument("--bo-batch-jobs", type=int, default=6)
    wrk.add_argument("--data-dir", type=Path, default=SHARDS)

    args = vars(parser.parse_args())
    func = args.pop("func")
    res = func(**args)
    if res:
        print(utc(), res, flush=True)


if __name__ == "__main__":
    main()
