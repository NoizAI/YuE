"""R10 4-GPU targeted counterfactual data generator using Guard-v8 & strict 1x BPM/lyric gates."""
import argparse
import fcntl
import math
import random
import time
from collections import Counter, defaultdict
from itertools import groupby
from pathlib import Path
from statistics import median

from r10_common import (
    BUCKETS,
    PROMPTS,
    R9_MODERN_PROMPTS,
    R9_SHARDS,
    SEED,
    SHARDS,
    aesthetic_bo_score_v10,
    append,
    bar_density,
    bpm_1x_matches,
    bpm_v10_matches,
    has_consec_interlude,
    has_midsong_intro,
    is_natural_end,
    leading_intro_bars,
    meter_matches,
    missing_sung_sections,
    note_syl_ratio,
    read,
    rows,
    save,
    utc,
    write_rows,
)
from r10_decode import symbolic_batch_v10
from r4_eval import audit
from r4_gen_data import bucket as duration_bucket
from r5_gen_data import vocal_quality
from r6_gen_bo_data import check_leaks, exclusions
from r8_train_lora import DEFAULT_WEIGHTS, annotate_r8

MREP_MAX = 0.54
SUNG_MIN = 0.54
REST_MAX = 3
SEC_MIN = 0.99
RATIO_MIN = 0.82
RATIO_MAX = 2.2
SHORT_INTRO_CAPS = ((55, 4), (90, 6))


def prepare_catalog(
    modern_path=R9_MODERN_PROMPTS,
    r9_shards_dir=R9_SHARDS,
    out_dir=SHARDS,
    bo_jobs=1200,
    num_shards=4,
    prompts_path=PROMPTS,
):
    modern_path, r9_shards_dir, out_dir = Path(modern_path), Path(r9_shards_dir), Path(out_dir)
    pool = list(rows(modern_path))
    assert len(pool) >= 600, f"expected >=600 modern prompts, got {len(pool)}"

    # Scan existing R9 accepted modern pairs so we maximize NEW counterfactual pairs!
    seen_pairs = set()
    have_buckets = defaultdict(set)
    if r9_shards_dir.exists():
        for k in range(num_shards):
            sp = r9_shards_dir / f"shard_{k}.jsonl"
            if not sp.exists():
                continue
            for r in rows(sp):
                if r.get("status") != "accepted":
                    continue
                sid = str(r["source_id"])
                b = int(r["bucket"])
                seen_pairs.add((sid, b))
                have_buckets[sid].add(b)

    rng = random.Random(SEED + 10)
    by_b = {b: [r for r in pool if int(r["bucket"]) == b] for b in BUCKETS}
    for b in BUCKETS:
        rng.shuffle(by_b[b])

    jobs = []
    per_b = bo_jobs // len(BUCKETS)
    extra = bo_jobs % len(BUCKETS)
    for i, b in enumerate(BUCKETS):
        quota = per_b + int(i < extra)
        # Pool 1 (~35%): own-bucket fill (especially helpful for sparse 45s/75s/270s).
        # Pool 2 (~65%): adjacent-bucket counterfactuals, prioritizing prompts that ALREADY have 1 bucket in R9!
        q_own = round(quota * 0.35)
        q_cf = quota - q_own

        own_cands = [r for r in by_b[b] if (str(r["source_id"]), b) not in seen_pairs]
        if len(own_cands) < q_own:
            own_cands = own_cands + [r for r in by_b[b] if (str(r["source_id"]), b) in seen_pairs]

        adj_bs = [BUCKETS[j] for j in (i - 1, i + 1) if 0 <= j < len(BUCKETS)]
        adj_pool = [r for ab in adj_bs for r in by_b[ab]]
        rng.shuffle(adj_pool)
        # Priority 0: prompt already accepted at another bucket in R9 and missing target bucket b.
        # Priority 1: prompt not yet accepted at bucket b.
        # Priority 2: fallback.
        adj_pool.sort(
            key=lambda r: (
                0 if (len(have_buckets[str(r["source_id"])]) >= 1 and (str(r["source_id"]), b) not in seen_pairs)
                else (1 if (str(r["source_id"]), b) not in seen_pairs else 2)
            )
        )
        for pnum, items in ((1, own_cands[:q_own]), (2, adj_pool[:q_cf])):
            for j, r in enumerate(items):
                jid = f"r10-bo4-{b}-p{pnum}-{j:04d}"
                seed = SEED + 100000 + 10000 * len(jobs)
                jobs.append(
                    dict(
                        r,
                        id=jid,
                        job_id=jid,
                        seed=seed,
                        base_seed=seed,
                        kind="bo4",
                        mode="base_guard_v8",
                        n_draws=4,
                        pool=pnum,
                        bucket=b,
                        target_s=b,
                    )
                )

    parts = [jobs[k::num_shards] for k in range(num_shards)]
    _, blocked = exclusions(Path(modern_path).parents[2] / "r5/data/clean_mix", Path(prompts_path))
    summary = dict(
        utc=utc(),
        total_jobs=len(jobs),
        r9_existing_pairs=len(seen_pairs),
        r9_existing_sources=len(have_buckets),
        seed=SEED + 10,
        sources=len(pool),
        num_shards=num_shards,
        shard_sizes=[len(p) for p in parts],
        buckets=dict(sorted(Counter(j["bucket"] for j in jobs).items())),
        pool_mix=dict(Counter(j["pool"] for j in jobs)),
        languages=dict(Counter(j.get("language", "unknown") for j in jobs)),
        **check_leaks(jobs, blocked),
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    if any(out_dir.glob("shard_[0-9]*.jsonl")):
        raise FileExistsError("refusing to overwrite existing R10 shard journals")
    for k, part in enumerate(parts):
        part_sorted = sorted(part, key=lambda x: (x["target_s"], x["pool"]))
        write_rows(out_dir / f"catalog_shard_{k}.jsonl", part_sorted)
    save(out_dir / "catalog_summary.json", summary)
    return summary


def enrich_v10(p, row):
    metrics = audit(p, row)
    valid = bool(row.get("abc_valid"))
    abc = row.get("stripped_abc") or ""
    style = p.get("style") or ""
    lyrics = p.get("lyrics") or ""
    quality = vocal_quality(abc) if valid else {}
    bars, sung, pct = bar_density(abc) if valid else (0, 0, 0.0)
    ib = leading_intro_bars(abc) if valid else 0
    rat = note_syl_ratio(lyrics, abc) if valid else 0.0
    return dict(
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
        missing_sung_sections=missing_sung_sections(lyrics, abc) if valid else True,
        meter_match=meter_matches(style, abc) if valid else False,
        bpm_1x_match=bpm_1x_matches(style, abc) if valid else False,
        bpm_v10_match=bpm_v10_matches(style, abc) if valid else False,
        natural_end=is_natural_end(row),
        selected_k=p["k"],
        selected_seed=p["seed"],
    )


def passes_v10(job, r):
    if not r.get("abc_valid") or r.get("truncated") or r.get("T_abc") is None:
        return False
    abc = r.get("stripped_abc") or ""
    if r.get("has_midsong_intro") or r.get("has_consec_interlude") or r.get("missing_sung_sections"):
        return False
    if "% outro" not in abc.lower():
        return False
    if not r.get("meter_match") or not r.get("bpm_v10_match"):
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
    if abs(float(r["T_abc"]) - float(job["target_s"])) > 2.5:
        return False
    b = int(job["bucket"])
    ib = r.get("intro_bars", 0)
    for max_b, cap in SHORT_INTRO_CAPS:
        if b <= max_b and ib > cap:
            return False
    return True


def select_v10(job, candidates):
    good = [r for r in candidates if passes_v10(job, r)]
    if good:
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
    for r in sorted(good, key=lambda x: aesthetic_bo_score_v10(job, x)):
        tgt = int(job["target_s"])
        bkt = int(duration_bucket(tgt))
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


class ShardProgressV10:
    def __init__(self, k, data_dir, catalog, previous):
        self.path = data_dir / f"shard_{k}_progress.json"
        self.shard_id = k
        self.total = len(catalog)
        self.done = set()
        self.by_bucket = Counter()
        self.accepted = Counter()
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
                stage="data_v10",
                shard_id=self.shard_id,
                done_jobs=n,
                total_jobs=self.total,
                accepted=acc,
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
    for tgt, group in groupby(jobs, key=lambda p: p["target_s"]):
        same = list(group)
        for i in range(0, len(same), batch_jobs):
            chunk = same[i:i + batch_jobs]
            cands = {j["job_id"]: [] for j in chunk}
            draws = [(j, dict(j, k=k, seed=j["base_seed"] + 1000 * k)) for j in chunk for k in range(j["n_draws"])]
            while draws:
                output = symbolic_batch_v10(
                    model,
                    [p for _, p in draws],
                    "base_guard_v8",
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
                    cands[jid].append(enrich_v10(p, row))
                    if len(cands[jid]) == j["n_draws"]:
                        rec = select_v10(j, cands[jid])
                        append(journal, rec)
                        progress.record(rec)
                del draws[:len(output)]
                progress.update(batch_size=len(output), target_s=tgt)


def shard(shard_id, num_shards=4, bo_batch_jobs=6, data_dir=SHARDS):
    import r5_eval_run as ev

    data_dir = Path(data_dir)
    summary = read(data_dir / "catalog_summary.json")
    catalog = {r["job_id"]: r for r in rows(data_dir / f"catalog_shard_{shard_id}.jsonl")}
    if num_shards != summary["num_shards"] or len(catalog) != summary["shard_sizes"][shard_id]:
        raise ValueError("shard layout differs from catalog")
    path = data_dir / f"shard_{shard_id}.jsonl"
    with path.open("a+") as journal:
        fcntl.flock(journal, fcntl.LOCK_EX | fcntl.LOCK_NB)
        progress = ShardProgressV10(shard_id, data_dir, catalog, rows(path))
        remaining = [p for key, p in catalog.items() if key not in progress.done]
        try:
            if remaining:
                import torch

                if torch.cuda.device_count() != 1:
                    raise RuntimeError("expected one visible GPU per data worker")
                model = ev.dp.base_model().requires_grad_(False)
                run_group(model, remaining, bo_batch_jobs, progress, journal)
            progress.update(status="ok" if len(progress.done) == len(catalog) else "partial")
        except BaseException:
            progress.update(status="failed")
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True)
    prep = sub.add_parser("prepare_catalog")
    prep.set_defaults(func=prepare_catalog)
    prep.add_argument("--modern-path", type=Path, default=R9_MODERN_PROMPTS)
    prep.add_argument("--r9-shards-dir", type=Path, default=R9_SHARDS)
    prep.add_argument("--out-dir", type=Path, default=SHARDS)
    prep.add_argument("--bo-jobs", type=int, default=1200)
    prep.add_argument("--num-shards", type=int, default=4)
    prep.add_argument("--prompts-path", type=Path, default=PROMPTS)

    wrk = sub.add_parser("shard")
    wrk.set_defaults(func=shard)
    wrk.add_argument("--shard-id", type=int, required=True)
    wrk.add_argument("--num-shards", type=int, default=4)
    wrk.add_argument("--bo-batch-jobs", type=int, default=6)
    wrk.add_argument("--data-dir", type=Path, default=SHARDS)

    args = vars(parser.parse_args())
    func = args.pop("func")
    res = func(**args)
    if res:
        print(utc(), res, flush=True)


if __name__ == "__main__":
    main()
