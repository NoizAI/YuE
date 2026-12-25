"""Build clean_unclocked_v8 with zero mid-song % intro, zero consec interludes, zero missing sections."""
import argparse
import os
import random
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean

from r8_common import (
    BUCKETS,
    CLEAN_BO6,
    CLEAN_MIX_SRC,
    CLEAN_V8,
    PROMPTS,
    SEED,
    SHARDS,
    bar_density,
    has_consec_interlude,
    has_midsong_intro,
    is_natural_end,
    leading_intro_bars,
    missing_sung_sections,
    note_syl_ratio,
    rows,
    save,
    utc,
    write_rows,
)
import duration_planner as dp
from r4_eval import audit
from r4_gen_data import bucket as duration_bucket
from r5_gen_data import vocal_quality
from r6_gen_bo_data import check_leaks, exclusions, identities

MREP_MAX = 0.45
SUNG_MIN = 0.58
REST_MAX = 2
SEC_MIN = 0.99
TERM_EMPTY_MAX = 1
RATIO_MIN = 0.65
RATIO_MAX = 2.2
SHORT_INTRO_CAPS = ((55, 4), (90, 6))
REPLAY_RATIO = 0.25
SOURCE_PRIORITY = ("nat_v8", "cm_p1", "bo4_v8", "bo6")


def score_candidate(r, src_tag, blocked):
    abc = r.get("stripped_abc") or ""
    if not abc or not r.get("abc_valid", True) or r.get("truncated"):
        return None
    if re.search(r"% \[(?:left=|budget:)", abc):
        return None
    if not blocked.isdisjoint(identities(r)):
        return None
    if has_midsong_intro(abc) or has_consec_interlude(abc):
        return None
    if missing_sung_sections(r.get("lyrics") or "", abc):
        return None
    if "% outro" not in abc.lower():
        return None
    try:
        dp.parse_abc(abc)
    except (ValueError, OverflowError):
        return None
    bars, sung, pct = bar_density(abc)
    if bars <= 0:
        return None
    m = audit(r, {"abc_valid": True, "stripped_abc": abc, "T_abc": r["T_abc"], "bars": r.get("bars", bars)})
    vq = vocal_quality(abc)
    mrep = m.get("motif_repetition")
    mrep = float(mrep) if mrep is not None else 0.0
    sec = m.get("section_alignment")
    sec_val = float(sec) if sec is not None else 1.0
    rest = int(vq.get("max_consec_sung_rest") or 0)
    ib = leading_intro_bars(abc)
    target_s = int(round(float(r["target_s"])))
    bucket = int(r.get("bucket", duration_bucket(target_s)))
    if bucket not in BUCKETS:
        return None
    if mrep > MREP_MAX or pct < SUNG_MIN or rest > REST_MAX or sec_val < SEC_MIN:
        return None
    if r.get("silence", 0) or r.get("meter_switches", 0) or r.get("terminal_empty_bars", 0) > TERM_EMPTY_MAX:
        return None
    for max_b, cap in SHORT_INTRO_CAPS:
        if bucket <= max_b and ib > cap:
            return None
    rat = note_syl_ratio(r.get("lyrics") or "", abc)
    if not (RATIO_MIN <= rat <= RATIO_MAX):
        return None
    keep = {
        k: r[k]
        for k in (
            "source_id",
            "style",
            "lyrics",
            "language",
            "genre",
            "artists",
            "group",
            "form",
            "structure",
            "tag_variant",
            "n_lines",
            "natural_bucket",
            "end_reason",
            "bpm_polished",
            "outro_source",
            "seed",
            "mean_base_nll",
        )
        if k in r
    }
    keep.setdefault("seed", SEED)
    nat_end = is_natural_end(keep)
    keep.update(
        source_id=str(r["source_id"]),
        stripped_abc=abc,
        T_abc=float(r["T_abc"]),
        target_s=target_s,
        bucket=bucket,
        mrep=mrep,
        motif_repetition=mrep,
        vocal_sung_pct=float(pct),
        vocal_total_bars=bars,
        vocal_sung_bars=sung,
        max_consec_sung_rest=rest,
        section_alignment=sec_val,
        note_syl_ratio=round(rat, 3),
        intro_bars=int(ib),
        seen_outro=True,
        natural_end=nat_end,
        src=src_tag,
        replay=False,
        roundtrip=True,
    )
    return keep


def sample_replay_natural(cond, ratio=REPLAY_RATIO):
    if not 0 <= ratio < 1:
        raise ValueError("replay ratio must be in [0, 1)")
    n = round(len(cond) * ratio / (1 - ratio))
    if n > len(cond):
        raise ValueError("replay requires more rows than available")
    rng = random.Random(SEED)
    groups = defaultdict(list)
    for r in cond:
        groups[r["bucket"], r.get("language", "unknown")].append(r)
    keys = list(groups)
    rng.shuffle(keys)
    sizes = {k: divmod(len(groups[k]) * n, len(cond)) for k in keys}
    keys.sort(key=lambda k: -sizes[k][1])
    extra = n - sum(q for q, _ in sizes.values())
    replay = []
    # Prefer strictly natural-ending rows (nat_v8 / cm_p1) for every replay slot.
    nat_pool_global = [r for r in cond if r["src"] in ("nat_v8", "cm_p1") or r["natural_end"]]
    used_ids = set()
    for i, k in enumerate(keys):
        quota = sizes[k][0] + int(i < extra)
        stratum = list(groups[k])
        rng.shuffle(stratum)
        stratum.sort(key=lambda x: (not x["natural_end"], SOURCE_PRIORITY.index(x["src"])))
        picked = []
        for r in stratum:
            if len(picked) >= quota:
                break
            if r["natural_end"] and r["id"] not in used_ids:
                picked.append(r)
                used_ids.add(r["id"])
        # Backfill any shortfall from global natural-end pool before touching non-natural rows.
        if len(picked) < quota:
            rng.shuffle(nat_pool_global)
            for r in nat_pool_global:
                if len(picked) >= quota:
                    break
                if r["id"] not in used_ids:
                    picked.append(r)
                    used_ids.add(r["id"])
        if len(picked) < quota:
            for r in stratum:
                if len(picked) >= quota:
                    break
                if r["id"] not in used_ids:
                    picked.append(r)
                    used_ids.add(r["id"])
        for r in picked:
            replay.append(dict(r, replay=True, id=r["id"] + "_replay"))
    return replay


def build(
    shards_dir=SHARDS,
    clean_mix_dir=CLEAN_MIX_SRC,
    clean_bo6_dir=CLEAN_BO6,
    out_dir=CLEAN_V8,
    prompts_path=PROMPTS,
    num_shards=4,
    replay_ratio=REPLAY_RATIO,
):
    shards_dir, clean_mix_dir, clean_bo6_dir, out_dir = map(
        Path, (shards_dir, clean_mix_dir, clean_bo6_dir, out_dir)
    )
    val, blocked = exclusions(clean_mix_dir, Path(prompts_path))

    pools = {k: [] for k in SOURCE_PRIORITY}
    raw_counts = Counter()

    if shards_dir.exists():
        for k in range(num_shards):
            sp = shards_dir / f"shard_{k}.jsonl"
            if not sp.exists():
                continue
            for r in rows(sp):
                if r.get("status") != "accepted":
                    continue
                tag = "nat_v8" if r.get("kind") == "nat" else "bo4_v8"
                raw_counts[tag] += 1
                scored = score_candidate(r, tag, blocked)
                if scored:
                    pools[tag].append(scored)

    if (clean_mix_dir / "train.jsonl").exists():
        for r in rows(clean_mix_dir / "train.jsonl"):
            if r.get("replay") or r.get("pool") != 1:
                continue
            raw_counts["cm_p1"] += 1
            scored = score_candidate(r, "cm_p1", blocked)
            if scored:
                pools["cm_p1"].append(scored)

    if (clean_bo6_dir / "train.jsonl").exists():
        for r in rows(clean_bo6_dir / "train.jsonl"):
            if r.get("replay"):
                continue
            raw_counts["bo6"] += 1
            scored = score_candidate(r, "bo6", blocked)
            if scored:
                pools["bo6"].append(scored)

    merged = {}
    for tag in SOURCE_PRIORITY:
        for item in pools[tag]:
            merged.setdefault((item["source_id"], item["target_s"]), item)
    cond = []
    for i, item in enumerate(
        sorted(merged.values(), key=lambda x: (x["bucket"], SOURCE_PRIORITY.index(x["src"]), x["source_id"], x["target_s"]))
    ):
        item["id"] = f"r8-{item['src']}-{item['bucket']}-{i:04d}"
        cond.append(item)
    if not cond:
        raise ValueError("no rows passed ultra-clean R8 filter")

    replay = sample_replay_natural(cond, replay_ratio)
    train = cond + replay
    checks = check_leaks(train, blocked)
    roundtrip_rate = sum(r["roundtrip"] for r in train) / len(train)
    mid_intro_cnt = sum(has_midsong_intro(r["stripped_abc"]) for r in train)
    consec_int_cnt = sum(has_consec_interlude(r["stripped_abc"]) for r in train)
    missing_sec_cnt = sum(missing_sung_sections(r.get("lyrics") or "", r["stripped_abc"]) for r in train)
    seen_outro_rate = fmean(r["seen_outro"] for r in train)
    assert checks["zero_leakage"] and checks["identity_overlap"] == 0 and roundtrip_rate == 1.0
    assert mid_intro_cnt == 0 and consec_int_cnt == 0 and missing_sec_cnt == 0 and seen_outro_rate == 1.0

    src_buckets = defaultdict(set)
    for r in cond:
        src_buckets[r["source_id"]].add(r["bucket"])
    cf_songs = sum(len(bs) >= 2 for bs in src_buckets.values())

    summary = dict(
        utc=utc(),
        train=len(train),
        cond=len(cond),
        replay=len(replay),
        val=len(val),
        seed=SEED,
        replay_ratio=replay_ratio,
        filters=dict(
            mrep_max=MREP_MAX,
            sung_min=SUNG_MIN,
            rest_max=REST_MAX,
            sec_min=SEC_MIN,
            term_empty_max=TERM_EMPTY_MAX,
            ratio_min=RATIO_MIN,
            ratio_max=RATIO_MAX,
            short_intro_caps=dict(SHORT_INTRO_CAPS),
        ),
        raw_counts=dict(raw_counts),
        filtered_counts={k: len(v) for k, v in pools.items()},
        src_mix=dict(Counter(r["src"] for r in cond)),
        replay_src_mix=dict(Counter(r["src"] for r in replay)),
        buckets={str(b): sum(r["bucket"] == b for r in cond) for b in BUCKETS},
        languages=dict(Counter(r.get("language", "unknown") for r in cond)),
        counterfactual_sources=cf_songs,
        mean_mrep=fmean(r["mrep"] for r in cond),
        mean_vocal_sung_pct=fmean(r["vocal_sung_pct"] for r in cond),
        mean_max_rest=fmean(r["max_consec_sung_rest"] for r in cond),
        mean_note_syl_ratio=fmean(r["note_syl_ratio"] for r in cond),
        natural_end_rate=fmean(r["natural_end"] for r in cond),
        replay_natural_end_rate=fmean(r["natural_end"] for r in replay) if replay else 1.0,
        midsong_intro_count=mid_intro_cnt,
        consec_interlude_count=consec_int_cnt,
        missing_sung_section_count=missing_sec_cnt,
        seen_outro_rate=seen_outro_rate,
        roundtrip_rate=roundtrip_rate,
        **checks,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    write_rows(out_dir / "train.jsonl", train)
    tmp = out_dir / f".val.{os.getpid()}.tmp"
    shutil.copyfile(clean_mix_dir / "val.jsonl", tmp)
    tmp.replace(out_dir / "val.jsonl")
    save(out_dir / "data_summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shards-dir", type=Path, default=SHARDS)
    parser.add_argument("--clean-mix-dir", type=Path, default=CLEAN_MIX_SRC)
    parser.add_argument("--clean-bo6-dir", type=Path, default=CLEAN_BO6)
    parser.add_argument("--out-dir", type=Path, default=CLEAN_V8)
    parser.add_argument("--prompts-path", type=Path, default=PROMPTS)
    parser.add_argument("--num-shards", type=int, default=4)
    parser.add_argument("--replay-ratio", type=float, default=REPLAY_RATIO)
    args = parser.parse_args()
    summary = build(**vars(args))
    print(utc(), "BUILT", args.out_dir, summary, flush=True)


if __name__ == "__main__":
    main()
