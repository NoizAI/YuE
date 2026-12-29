"""R11 4-GPU targeted harvest of 100% strict natural-end modern songs using Guard-v9."""
from __future__ import annotations

import argparse
import fcntl
import random
import time
from collections import Counter, defaultdict
from itertools import groupby
from pathlib import Path
from statistics import median

import r11_common  # noqa: F401
from r11_common import (
    BUCKETS,
    PROMPTS,
    R9_MODERN_PROMPTS,
    R9_SHARDS,
    SEED,
    SHARDS,
    aesthetic_bo_score_v11,
    append,
    bar_density,
    bpm_1x_matches,
    bpm_v10_matches,
    has_consec_interlude,
    has_midsong_intro,
    interlude_count,
    is_strict_natural_end,
    last_bar_has_vocal,
    leading_intro_bars,
    max_consec_repeat_blocks,
    meter_matches,
    missing_sung_sections,
    note_syl_ratio,
    read,
    rows,
    save,
    sec_after_outro,
    utc,
    write_rows,
)
from r11_decode import symbolic_batch_v11
from r11_protocol import annotate_r11
from r4_eval import audit
from r5_gen_data import vocal_quality
from r6_gen_bo_data import check_leaks, exclusions

MREP_MAX = 0.45
SUNG_MIN = 0.54
REST_MAX = 3
SEC_MIN = 0.99
RATIO_MIN = 0.85
RATIO_MAX = 2.2
MAX_INTERLUDES = 2
SHORT_INTRO_CAPS = ((55, 4), (90, 6))


def prepare_catalog(
    modern_path=R9_MODERN_PROMPTS,
    r9_shards_dir=R9_SHARDS,
    out_dir=SHARDS,
    bo_jobs=960,
    num_shards=4,
    prompts_path=PROMPTS,
):
    modern_path, r9_shards_dir, out_dir = Path(modern_path), Path(r9_shards_dir), Path(out_dir)
    pool = list(rows(modern_path))
    assert len(pool) >= 600, f"expected >=600 modern prompts, got {len(pool)}"

    # Track strict natural-end coverage already present in R9 so we prioritize gaps (45/75/270 + counterfactuals).
    seen_nat_pairs = set()
    have_buckets = defaultdict(set)
    if r9_shards_dir.exists():
        for k in range(num_shards):
            sp = r9_shards_dir / f"shard_{k}.jsonl"
            if not sp.exists():
                continue
            for r in rows(sp):
                if r.get("status") != "accepted":
                    continue
                if r.get("end_reason") == "sampled_abc_end" and r.get("outro_source") == "natural":
                    sid = str(r["source_id"])
                    b = int(r["bucket"])
                    seen_nat_pairs.add((sid, b))
                    have_buckets[sid].add(b)

    rng = random.Random(SEED + 21)
    by_b = {b: [r for r in pool if int(r["bucket"]) == b] for b in BUCKETS}
    for b in BUCKETS:
        rng.shuffle(by_b[b])

    # Heavier allocation on sparse natural-end buckets: 45s, 75s, 270s!
    bucket_weights = {45: 1.25, 75: 1.25, 105: 0.9, 150: 0.8, 210: 0.8, 270: 1.25}
    wsum = sum(bucket_weights.values())
    quotas = {b: round(bo_jobs * bucket_weights[b] / wsum) for b in BUCKETS}

    jobs = []
    for i, b in enumerate(BUCKETS):
        quota = quotas[b]
        q_own = round(quota * 0.45)
        q_cf = quota - q_own

        own_cands = [r for r in by_b[b] if (str(r["source_id"]), b) not in seen_nat_pairs]
        if len(own_cands) < q_own:
            own_cands += [r for r in by_b[b] if (str(r["source_id"]), b) in seen_nat_pairs]

        adj_bs = [BUCKETS[j] for j in (i - 1, i + 1) if 0 <= j < len(BUCKETS)]
        adj_pool = [r for ab in adj_bs for r in by_b[ab]]
        rng.shuffle(adj_pool)
        adj_pool.sort(
            key=lambda r: (
                0 if (len(have_buckets[str(r["source_id"])]) >= 1 and (str(r["source_id"]), b) not in seen_nat_pairs)
                else (1 if (str(r["source_id"]), b) not in seen_nat_pairs else 2)
            )
        )
        for pnum, items in ((1, own_cands[:q_own]), (2, adj_pool[:q_cf])):
            for j, r in enumerate(items):
                jid = f"r11-nat-{b}-p{pnum}-{j:04d}"
                seed = SEED + 500000 + 10000 * len(jobs)
                jobs.append(
                    dict(
                        r,
                        id=jid,
                        job_id=jid,
                        seed=seed,
                        base_seed=seed,
                        kind="bo4",
                        mode="base_guard_v9",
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
        r9_strict_nat_pairs=len(seen_nat_pairs),
        num_shards=num_shards,
        shard_sizes=[len(p) for p in parts],
        buckets=dict(sorted(Counter(j["bucket"] for j in jobs).items())),
        pool_mix=dict(Counter(j["pool"] for j in jobs)),
        **check_leaks(jobs, blocked),
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    if any(out_dir.glob("shard_[0-9]*.jsonl")):
        raise FileExistsError("refusing to overwrite existing R11 shard journals")
    for k, part in enumerate(parts):
        write_rows(out_dir / f"catalog_shard_{k}.jsonl", sorted(part, key=lambda x: (x["target_s"], x["pool"])))
    save(out_dir / "catalog_summary.json", summary)
    return summary


def enrich_v11(p, row):
    metrics = audit(p, row)
    valid = bool(row.get("abc_valid"))
    abc = row.get("stripped_abc") or ""
    vq = vocal_quality(abc) if valid else {}
    bars, sung, pct = bar_density(abc) if valid else (0, 0, 0.0)
    rat = note_syl_ratio(p["lyrics"], abc) if valid else 0.0
    out = dict(
        row,
        **metrics,
        vocal_total_bars=bars,
        vocal_sung_bars=sung,
        vocal_sung_pct=pct,
        max_consec_sung_rest=vq.get("max_consec_sung_rest"),
        note_syl_ratio=round(rat, 3),
        has_midsong_intro=has_midsong_intro(abc) if valid else False,
        has_consec_interlude=has_consec_interlude(abc) if valid else False,
        missing_sung_sections=missing_sung_sections(p["lyrics"], abc) if valid else True,
        meter_match=meter_matches(p["style"], abc) if valid else False,
        bpm_1x_match=bpm_1x_matches(p["style"], abc) if valid else False,
        bpm_match=bpm_v10_matches(p["style"], abc) if valid else False,
    )
    out["aesthetic_bo_score_v11"] = aesthetic_bo_score_v11(p, out)
    return out


def reject_reason(p, r):
    if not r.get("abc_valid") or r.get("truncated"):
        return "invalid_abc"
    if r.get("guard_error"):
        return "guard_error"
    if not is_strict_natural_end(r):
        return "not_strict_natural_end"
    abc = r.get("stripped_abc") or ""
    tgt = float(p["target_s"])
    if abs(float(r["T_abc"]) - tgt) > max(5.0, 0.05 * tgt):
        return "duration_miss"
    if r.get("has_midsong_intro") or r.get("has_consec_interlude") or sec_after_outro(abc):
        return "bad_section_structure"
    if last_bar_has_vocal(abc):
        return "last_bar_has_vocal"
    if interlude_count(abc) > MAX_INTERLUDES or max_consec_repeat_blocks(abc) >= 2:
        return "excess_repeat"
    if r.get("missing_sung_sections"):
        return "missing_sung_section"
    if not r.get("meter_match"):
        return "meter_mismatch"
    if not r.get("bpm_match"):
        return "bpm_mismatch"
    if float(r.get("motif_repetition") or 0.0) > MREP_MAX:
        return "mrep_high"
    if float(r.get("vocal_sung_pct") or 0.0) < SUNG_MIN:
        return "low_sung_pct"
    if int(r.get("max_consec_sung_rest") or 0) > REST_MAX:
        return "high_rest"
    sec = r.get("section_alignment")
    if sec is not None and float(sec) < SEC_MIN:
        return "section_misaligned"
    if not (RATIO_MIN <= float(r.get("note_syl_ratio") or 0.0) <= RATIO_MAX):
        return "note_syl_ratio"
    ib = leading_intro_bars(abc)
    for max_b, cap in SHORT_INTRO_CAPS:
        if tgt <= max_b and ib > cap:
            return "long_intro"
    # Verify clocked R11 BPE roundtrip cleanly right at harvest time!
    try:
        annotate_r11(
            dict(p, stripped_abc=abc, target_s=int(round(float(r["T_abc"]))), replay=False),
            (1.0, 3.0, 5.0, 6.0),
            clocked=True,
            replay=False,
            verify=True,
        )
    except Exception:
        return "roundtrip_clocked"
    return None


def run_shard(shard_id: int, num_shards: int = 4, batch_size: int = 12):
    import torch
    import duration_planner as dp

    if torch.cuda.device_count() != 1:
        raise RuntimeError("shard worker requires one visible GPU")
    catalog = list(rows(SHARDS / f"catalog_shard_{shard_id}.jsonl"))
    out_path = SHARDS / f"shard_{shard_id}.jsonl"
    prog_path = SHARDS / f"shard_{shard_id}_progress.json"

    done_ids = set()
    accepted = attempts_cands = 0
    rejects = Counter()
    buckets_acc = Counter()
    if out_path.exists():
        for rec in rows(out_path):
            done_ids.add(rec["job_id"])
            attempts_cands += int(rec.get("n_candidates") or 0)
            if rec.get("status") == "accepted":
                accepted += 1
                buckets_acc[str(rec["bucket"])] += 1
            else:
                rejects[rec.get("reason", "unknown")] += 1

    todo = [j for j in catalog if j["job_id"] not in done_ids]
    model = dp.base_model().requires_grad_(False)
    t0 = time.monotonic()
    with open(f"/tmp/yue2-r11-shard-{shard_id}.lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        # Expand Bo4 draws and group by target bucket so batches pack tightly.
        draws_all = [
            (j, k, dict(j, seed=j["base_seed"] + 1000 * k))
            for j in todo
            for k in range(int(j.get("n_draws", 4)))
        ]
        # Process 3 jobs (=12 draws) per batch to commit incrementally.
        jobs_per_chunk = max(1, batch_size // 4)
        for cursor in range(0, len(todo), jobs_per_chunk):
            job_chunk = todo[cursor:cursor + jobs_per_chunk]
            flat = [
                (j, k, dict(j, seed=j["base_seed"] + 1000 * k))
                for j in job_chunk
                for k in range(int(j.get("n_draws", 4)))
            ]
            pos = 0
            by_job = defaultdict(list)
            while pos < len(flat):
                sub = flat[pos:pos + batch_size]
                outs = symbolic_batch_v11(
                    model,
                    [x[2] for x in sub],
                    "base_guard_v9",
                    use_section_guard=True,
                    fuse_projections=True,
                    track_nll=True,
                )
                for (j, k, _), r in zip(sub, outs):
                    by_job[j["job_id"]].append(enrich_v11(j, r))
                pos += len(outs)
            for j in job_chunk:
                cands = by_job[j["job_id"]]
                attempts_cands += len(cands)
                good = []
                last_reason = "no_candidates"
                for c in cands:
                    rsn = reject_reason(j, c)
                    if rsn is None:
                        good.append(c)
                    else:
                        last_reason = rsn
                if good:
                    best = min(good, key=lambda x: x["aesthetic_bo_score_v11"])
                    rec = dict(
                        **{k: j[k] for k in ("job_id", "source_id", "title", "language", "genre", "style", "lyrics", "bucket", "natural_bucket", "target_s", "pool", "n_lines", "form", "structure") if k in j},
                        status="accepted",
                        n_candidates=len(cands),
                        n_good=len(good),
                        **{k: best[k] for k in ("stripped_abc", "T_abc", "bpm", "bars", "end_reason", "outro_source", "bpm_polished", "motif_repetition", "vocal_sung_pct", "max_consec_sung_rest", "note_syl_ratio", "mean_base_nll", "section_alignment", "aesthetic_bo_score_v11") if k in best},
                        seed=j["base_seed"],
                    )
                    accepted += 1
                    buckets_acc[str(j["bucket"])] += 1
                else:
                    rec = dict(
                        job_id=j["job_id"],
                        source_id=j["source_id"],
                        bucket=j["bucket"],
                        target_s=j["target_s"],
                        pool=j["pool"],
                        status="rejected",
                        reason=last_reason,
                        n_candidates=len(cands),
                    )
                    rejects[last_reason] += 1
                done_ids.add(j["job_id"])
                with out_path.open("a", encoding="utf-8") as handle:
                    append(handle, rec)
            elapsed = time.monotonic() - t0
            done_jobs = len(done_ids)
            rem_jobs = len(catalog) - done_jobs
            rate = (attempts_cands / max(1e-3, elapsed)) * 60.0
            eta_s = (rem_jobs * elapsed / max(1, done_jobs - (len(catalog) - len(todo)))) if done_jobs > (len(catalog) - len(todo)) else None
            save(
                prog_path,
                dict(
                    utc=utc(),
                    shard=shard_id,
                    status="running" if rem_jobs > 0 else "ok",
                    done_jobs=done_jobs,
                    total_jobs=len(catalog),
                    accepted=accepted,
                    attempts_candidates=attempts_cands,
                    acceptance_rate=accepted / max(1, done_jobs),
                    candidates_per_min=rate,
                    eta_s=eta_s,
                    buckets=dict(sorted(buckets_acc.items())),
                    rejects=dict(rejects.most_common(8)),
                ),
            )
    save(
        prog_path,
        dict(
            utc=utc(),
            shard=shard_id,
            status="ok",
            done_jobs=len(done_ids),
            total_jobs=len(catalog),
            accepted=accepted,
            attempts_candidates=attempts_cands,
            acceptance_rate=accepted / max(1, len(done_ids)),
            buckets=dict(sorted(buckets_acc.items())),
            rejects=dict(rejects.most_common(8)),
        ),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    pc = sub.add_parser("prepare_catalog")
    pc.add_argument("--bo-jobs", type=int, default=960)
    pc.add_argument("--num-shards", type=int, default=4)
    rs = sub.add_parser("shard")
    rs.add_argument("--shard-id", type=int, required=True)
    rs.add_argument("--num-shards", type=int, default=4)
    rs.add_argument("--batch-size", type=int, default=12)
    args = p.parse_args()
    if args.cmd == "prepare_catalog":
        res = prepare_catalog(bo_jobs=args.bo_jobs, num_shards=args.num_shards)
        print(utc(), "R11_CATALOG_READY", res, flush=True)
    else:
        run_shard(args.shard_id, args.num_shards, args.batch_size)


if __name__ == "__main__":
    main()
