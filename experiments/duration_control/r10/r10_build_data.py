"""Build clean_modern_v10: Guard-v8 counterfactual modern + strict R9 modern + clean QQ."""
import argparse
import os
import random
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean

from r10_common import (
    BUCKETS,
    CLEAN_BO6,
    CLEAN_MIX_SRC,
    CLEAN_V8,
    CLEAN_V10,
    PROMPTS,
    R9_SHARDS,
    SEED,
    SHARDS,
    bar_density,
    bpm_1x_matches,
    bpm_matches,
    bpm_v10_matches,
    has_consec_interlude,
    has_midsong_intro,
    is_clean_modern_qq,
    is_natural_end,
    leading_intro_bars,
    meter_matches,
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

MREP_MAX = 0.54
SUNG_MIN = 0.54
REST_MAX = 3
SEC_MIN = 0.99
TERM_EMPTY_MAX = 1
RATIO_MIN = 0.82
RATIO_MAX = 2.2
SHORT_INTRO_CAPS = ((55, 4), (90, 6))
REPLAY_RATIO = 0.30
SOURCE_PRIORITY = ("modern_v10_bo4", "modern_r9_nat", "modern_r9_bo4", "qq_nat_clean", "qq_bo_clean")


def score_candidate(r, src_tag, blocked):
    is_qq = src_tag.startswith("qq_")
    if is_qq and not is_clean_modern_qq(r):
        return None
    abc = r.get("stripped_abc") or ""
    style = r.get("style") or ""
    lyrics = r.get("lyrics") or ""
    if not abc or not r.get("abc_valid", True) or r.get("truncated"):
        return None
    if re.search(r"% \[(?:left=|budget:)", abc):
        return None
    if not blocked.isdisjoint(identities(r)):
        return None
    if has_midsong_intro(abc) or has_consec_interlude(abc):
        return None
    if missing_sung_sections(lyrics, abc):
        return None
    if "% outro" not in abc.lower():
        return None
    if not meter_matches(style, abc):
        return None
    if not is_qq and not bpm_v10_matches(style, abc):
        return None
    if is_qq and not bpm_matches(style, abc):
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
    mrep = float(m.get("motif_repetition") or 0.0)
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
    rat = note_syl_ratio(lyrics, abc)
    if not (RATIO_MIN <= rat <= RATIO_MAX):
        return None
    keep = {
        k: r[k]
        for k in (
            "source_id", "title", "style", "lyrics", "language", "genre", "artists",
            "group", "form", "structure", "tag_variant", "n_lines", "natural_bucket",
            "end_reason", "bpm_polished", "outro_source", "seed", "mean_base_nll",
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
        meter_match=True,
        bpm_1x_match=bpm_1x_matches(style, abc),
        bpm_match=bpm_matches(style, abc),
        natural_end=nat_end,
        src=src_tag,
        replay=False,
        roundtrip=True,
    )
    return keep


def sample_replay_modern_natural(cond, ratio=REPLAY_RATIO):
    n = round(len(cond) * ratio / (1 - ratio))
    if n > len(cond):
        raise ValueError("replay requires more rows than available")
    rng = random.Random(SEED + 10)
    groups = defaultdict(list)
    for r in cond:
        groups[r["bucket"], r.get("language", "unknown")].append(r)
    keys = list(groups)
    rng.shuffle(keys)
    sizes = {k: divmod(len(groups[k]) * n, len(cond)) for k in keys}
    keys.sort(key=lambda k: -sizes[k][1])
    extra = n - sum(q for q, _ in sizes.values())
    nat_global = sorted(
        [r for r in cond if r["natural_end"]],
        key=lambda x: (0 if x["src"] == "modern_r9_nat" else (1 if x["src"].startswith("modern_") else 2), rng.random()),
    )
    used = set()
    replay = []
    for i, k in enumerate(keys):
        quota = sizes[k][0] + int(i < extra)
        stratum = list(groups[k])
        rng.shuffle(stratum)
        stratum.sort(key=lambda x: (not x["natural_end"], SOURCE_PRIORITY.index(x["src"])))
        picked = []
        for r in stratum:
            if len(picked) >= quota:
                break
            if r["natural_end"] and r["id"] not in used:
                picked.append(r)
                used.add(r["id"])
        if len(picked) < quota:
            for r in nat_global:
                if len(picked) >= quota:
                    break
                if r["id"] not in used:
                    picked.append(r)
                    used.add(r["id"])
        if len(picked) < quota:
            for r in stratum:
                if len(picked) >= quota:
                    break
                if r["id"] not in used:
                    picked.append(r)
                    used.add(r["id"])
        for r in picked:
            replay.append(dict(r, replay=True, id=r["id"] + "_replay"))
    return replay


def build(
    shards_dir=SHARDS,
    r9_shards_dir=R9_SHARDS,
    clean_mix_dir=CLEAN_MIX_SRC,
    clean_bo6_dir=CLEAN_BO6,
    clean_v8_dir=CLEAN_V8,
    out_dir=CLEAN_V10,
    prompts_path=PROMPTS,
    num_shards=4,
    replay_ratio=REPLAY_RATIO,
    modern_min_share=0.65,
):
    shards_dir, r9_shards_dir, clean_mix_dir, clean_bo6_dir, clean_v8_dir, out_dir = map(
        Path, (shards_dir, r9_shards_dir, clean_mix_dir, clean_bo6_dir, clean_v8_dir, out_dir)
    )
    val, blocked = exclusions(clean_mix_dir, Path(prompts_path))

    pools = {k: [] for k in SOURCE_PRIORITY}
    raw_counts = Counter()

    # 1. New R10 Guard-v8 modern counterfactual shards.
    if shards_dir.exists():
        for k in range(num_shards):
            sp = shards_dir / f"shard_{k}.jsonl"
            if not sp.exists():
                continue
            for r in rows(sp):
                if r.get("status") != "accepted":
                    continue
                raw_counts["modern_v10_bo4"] += 1
                sc = score_candidate(r, "modern_v10_bo4", blocked)
                if sc:
                    pools["modern_v10_bo4"].append(sc)

    # 2. Re-filtered R9 modern shards (stricter mrep/ratio/1x-BPM).
    if r9_shards_dir.exists():
        for k in range(num_shards):
            sp = r9_shards_dir / f"shard_{k}.jsonl"
            if not sp.exists():
                continue
            for r in rows(sp):
                if r.get("status") != "accepted":
                    continue
                tag = "modern_r9_nat" if r.get("kind") == "nat" else "modern_r9_bo4"
                raw_counts[tag] += 1
                sc = score_candidate(r, tag, blocked)
                if sc:
                    pools[tag].append(sc)

    # 3. Clean modern QQ rows (strictly capped to keep modern >= modern_min_share).
    if (clean_v8_dir / "train.jsonl").exists():
        for r in rows(clean_v8_dir / "train.jsonl"):
            if r.get("replay"):
                continue
            tag = "qq_nat_clean" if is_natural_end(r) else "qq_bo_clean"
            raw_counts["v8_" + tag] += 1
            sc = score_candidate(r, tag, blocked)
            if sc:
                pools[tag].append(sc)
    if (clean_mix_dir / "train.jsonl").exists():
        for r in rows(clean_mix_dir / "train.jsonl"):
            if r.get("replay") or r.get("pool") != 1:
                continue
            raw_counts["cm_p1"] += 1
            sc = score_candidate(r, "qq_nat_clean", blocked)
            if sc:
                pools["qq_nat_clean"].append(sc)
    if (clean_bo6_dir / "train.jsonl").exists():
        for r in rows(clean_bo6_dir / "train.jsonl"):
            if r.get("replay"):
                continue
            raw_counts["bo6"] += 1
            sc = score_candidate(r, "qq_bo_clean", blocked)
            if sc:
                pools["qq_bo_clean"].append(sc)

    # Dedup by (source_id, bucket) prioritizing natural-end modern > v10_bo4 > r9_bo4.
    modern_merged = {}
    for tag in ("modern_r9_nat", "modern_v10_bo4", "modern_r9_bo4"):
        for it in pools[tag]:
            modern_merged.setdefault((it["source_id"], it["bucket"]), it)
    modern_rows = list(modern_merged.values())

    qq_merged = {}
    for tag in ("qq_nat_clean", "qq_bo_clean"):
        for it in pools[tag]:
            key = (it["source_id"], it["bucket"])
            if key not in modern_merged:
                qq_merged.setdefault(key, it)
    qq_rows = list(qq_merged.values())
    rng = random.Random(SEED + 10)
    rng.shuffle(qq_rows)
    qq_rows.sort(key=lambda x: (not x["natural_end"], 0 if x["bpm_1x_match"] else 1))
    if modern_rows and modern_min_share > 0:
        qq_cap = int(len(modern_rows) * (1.0 - modern_min_share) / modern_min_share)
        qq_rows = qq_rows[:qq_cap]

    cond = []
    for i, item in enumerate(
        sorted(modern_rows + qq_rows, key=lambda x: (x["bucket"], SOURCE_PRIORITY.index(x["src"]), x["source_id"], x["target_s"]))
    ):
        item["id"] = f"r10-{item['src']}-{item['bucket']}-{i:04d}"
        cond.append(item)
    if not cond:
        raise ValueError("no rows passed R10 filter")

    replay = sample_replay_modern_natural(cond, replay_ratio)
    train = cond + replay
    checks = check_leaks(train, blocked)
    roundtrip_rate = sum(r["roundtrip"] for r in train) / len(train)
    mid_intro_cnt = sum(has_midsong_intro(r["stripped_abc"]) for r in train)
    consec_int_cnt = sum(has_consec_interlude(r["stripped_abc"]) for r in train)
    missing_sec_cnt = sum(missing_sung_sections(r.get("lyrics") or "", r["stripped_abc"]) for r in train)
    meter_mm_cnt = sum(not r["meter_match"] for r in train)
    seen_outro_rate = fmean(r["seen_outro"] for r in train)
    rep_nat_rate = fmean(r["natural_end"] for r in replay) if replay else 1.0
    modern_share = sum(r["src"].startswith("modern_") for r in cond) / len(cond)
    by_src = Counter(r["source_id"] for r in cond)
    cf_sources = sum(1 for v in by_src.values() if v >= 2)

    assert checks["zero_leakage"] and checks["identity_overlap"] == 0 and roundtrip_rate == 1.0
    assert mid_intro_cnt == 0 and consec_int_cnt == 0 and missing_sec_cnt == 0
    assert meter_mm_cnt == 0 and seen_outro_rate == 1.0
    assert rep_nat_rate >= 0.98, f"replay natural end rate too low: {rep_nat_rate}"

    summary = dict(
        utc=utc(),
        train=len(train),
        cond=len(cond),
        replay=len(replay),
        val=len(val),
        seed=SEED + 10,
        replay_ratio=replay_ratio,
        modern_share=modern_share,
        counterfactual_sources=cf_sources,
        unique_sources=len(by_src),
        raw_counts=dict(raw_counts),
        filtered_counts={k: len(v) for k, v in pools.items()},
        src_mix=dict(Counter(r["src"] for r in cond)),
        replay_src_mix=dict(Counter(r["src"] for r in replay)),
        buckets={str(b): sum(r["bucket"] == b for r in cond) for b in BUCKETS},
        languages=dict(Counter(r.get("language", "unknown") for r in cond).most_common()),
        top_genres=dict(Counter(r.get("genre", "unknown") for r in cond).most_common(20)),
        mean_mrep=fmean(r["mrep"] for r in cond),
        mean_note_syl_ratio=fmean(r["note_syl_ratio"] for r in cond),
        mean_vocal_sung_pct=fmean(r["vocal_sung_pct"] for r in cond),
        mean_max_rest=fmean(r["max_consec_sung_rest"] for r in cond),
        bpm_1x_match_rate=fmean(r["bpm_1x_match"] for r in cond),
        bpm_match_rate=fmean(r["bpm_match"] for r in cond),
        natural_end_rate=fmean(r["natural_end"] for r in cond),
        replay_natural_end_rate=rep_nat_rate,
        midsong_intro_count=mid_intro_cnt,
        consec_interlude_count=consec_int_cnt,
        missing_sung_section_count=missing_sec_cnt,
        meter_mismatch_count=meter_mm_cnt,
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
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--shards-dir", type=Path, default=SHARDS)
    p.add_argument("--r9-shards-dir", type=Path, default=R9_SHARDS)
    p.add_argument("--clean-mix-dir", type=Path, default=CLEAN_MIX_SRC)
    p.add_argument("--clean-bo6-dir", type=Path, default=CLEAN_BO6)
    p.add_argument("--clean-v8-dir", type=Path, default=CLEAN_V8)
    p.add_argument("--out-dir", type=Path, default=CLEAN_V10)
    p.add_argument("--prompts-path", type=Path, default=PROMPTS)
    p.add_argument("--num-shards", type=int, default=4)
    p.add_argument("--replay-ratio", type=float, default=REPLAY_RATIO)
    p.add_argument("--modern-min-share", type=float, default=0.65)
    args = p.parse_args()
    summary = build(**vars(args))
    print(utc(), "BUILT", args.out_dir, summary, flush=True)


if __name__ == "__main__":
    main()
