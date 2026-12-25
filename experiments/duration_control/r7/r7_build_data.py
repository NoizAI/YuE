"""Build ultra-gold unclocked dataset clean_unclocked_v7 from clean_mix + clean_bo6."""
import argparse
import re
import shutil
import os
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean

from r7_common import (
    BUCKETS, CLEAN_BO6, CLEAN_MIX_SRC, CLEAN_V7, PROMPTS, SEED,
    bar_density, read, rows, save, utc, write_rows,
)
import duration_planner as dp
from r4_eval import audit
from r5_gen_data import vocal_quality
from r6_gen_bo_data import check_leaks, exclusions, identities

MREP_MAX = 0.42
SUNG_MIN = 0.58
REST_MAX = 2
SEC_MIN = 0.99
TERM_EMPTY_MAX = 1
SHORT_INTRO_CAPS = ((55, 4), (90, 6))
REPLAY_RATIO = 0.25
SOURCE_PRIORITY = ("cm_p1", "bo6", "cm_p2")


def leading_intro_bars(abc):
    secs = re.split(r"(?m)^% ", abc or "")
    if len(secs) < 2:
        return 0
    first = secs[1]
    if not first.lower().startswith("intro"):
        return 0
    bars, _, _ = bar_density(first)
    return bars


def score_candidate(r, src_tag, blocked):
    abc = r.get("stripped_abc") or ""
    if not abc or not r.get("abc_valid", True) or r.get("truncated"):
        return None
    if re.search(r"% \[(?:left=|budget:)", abc):
        return None
    if not blocked.isdisjoint(identities(r)):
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
    if mrep is None:
        mrep = 0.0
    sec = m.get("section_alignment")
    sec_val = sec if sec is not None else 1.0
    rest = vq.get("max_consec_sung_rest") or 0
    ib = leading_intro_bars(abc)
    target_s = int(round(r["target_s"]))
    bucket = int(r.get("bucket", target_s))
    if bucket not in BUCKETS:
        return None
    if mrep > MREP_MAX or pct < SUNG_MIN or rest > REST_MAX or sec_val < SEC_MIN:
        return None
    if r.get("silence", 0) or r.get("meter_switches", 0) or r.get("terminal_empty_bars", 0) > TERM_EMPTY_MAX:
        return None
    for max_b, cap in SHORT_INTRO_CAPS:
        if bucket <= max_b and ib > cap:
            return None
    keep = {k: r[k] for k in ("source_id", "style", "lyrics", "language", "genre",
                              "artists", "group", "form", "structure", "tag_variant",
                              "n_lines", "natural_bucket", "end_reason", "bpm_polished",
                              "outro_source", "seed") if k in r}
    keep.setdefault("seed", SEED)
    keep.update(
        source_id=str(r["source_id"]),
        stripped_abc=abc,
        T_abc=float(r["T_abc"]),
        target_s=target_s,
        bucket=bucket,
        mrep=float(mrep),
        motif_repetition=float(mrep),
        vocal_sung_pct=float(pct),
        vocal_total_bars=bars,
        vocal_sung_bars=sung,
        max_consec_sung_rest=int(rest),
        section_alignment=float(sec_val),
        intro_bars=int(ib),
        seen_outro="% outro" in abc.lower(),
        src=src_tag,
        replay=False,
        roundtrip=True,
    )
    return keep


def sample_replay_priority(cond, ratio=REPLAY_RATIO):
    import random
    if not 0 <= ratio < 1:
        raise ValueError("replay ratio must be in [0, 1)")
    n = round(len(cond) * ratio / (1 - ratio))
    if n > len(cond):
        raise ValueError("replay requires more rows than available")
    rng = random.Random(SEED)
    groups = defaultdict(list)
    for r in cond:
        groups[r["bucket"], r["language"]].append(r)
    keys = list(groups)
    rng.shuffle(keys)
    sizes = {k: divmod(len(groups[k]) * n, len(cond)) for k in keys}
    keys.sort(key=lambda k: -sizes[k][1])
    extra = n - sum(q for q, _ in sizes.values())
    replay = []
    for i, k in enumerate(keys):
        quota = sizes[k][0] + int(i < extra)
        pool = list(groups[k])
        rng.shuffle(pool)
        # Prefer natural-ending Base hindsight (cm_p1) rows for replay anchor.
        pool.sort(key=lambda x: SOURCE_PRIORITY.index(x["src"]))
        for r in pool[:quota]:
            replay.append(dict(r, replay=True, id=r["id"] + "_replay"))
    return replay


def build(clean_mix_dir=CLEAN_MIX_SRC, clean_bo6_dir=CLEAN_BO6, out_dir=CLEAN_V7,
          prompts_path=PROMPTS, replay_ratio=REPLAY_RATIO):
    clean_mix_dir, clean_bo6_dir, out_dir = map(Path, (clean_mix_dir, clean_bo6_dir, out_dir))
    val, blocked = exclusions(clean_mix_dir, Path(prompts_path))

    pools = {"cm_p1": [], "bo6": [], "cm_p2": []}
    raw_counts = Counter()
    for r in rows(clean_mix_dir / "train.jsonl"):
        if r.get("replay"):
            continue
        tag = "cm_p1" if r.get("pool") == 1 else "cm_p2"
        raw_counts[tag] += 1
        scored = score_candidate(r, tag, blocked)
        if scored:
            pools[tag].append(scored)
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
            merged.setdefault((item["source_id"], item["bucket"]), item)
    cond = []
    for i, item in enumerate(sorted(merged.values(), key=lambda x: (x["bucket"], SOURCE_PRIORITY.index(x["src"]), x["source_id"]))):
        item["id"] = f"r7-{item['src']}-{item['bucket']}-{i:04d}"
        cond.append(item)
    if not cond:
        raise ValueError("no rows passed ultra-gold R7 filter")

    replay = sample_replay_priority(cond, replay_ratio)
    train = cond + replay
    checks = check_leaks(train, blocked)
    roundtrip_rate = sum(r["roundtrip"] for r in train) / len(train)
    assert checks["zero_leakage"] and checks["identity_overlap"] == 0 and roundtrip_rate == 1.0

    summary = dict(
        utc=utc(),
        train=len(train),
        cond=len(cond),
        replay=len(replay),
        val=len(val),
        seed=SEED,
        replay_ratio=replay_ratio,
        filters=dict(
            mrep_max=MREP_MAX, sung_min=SUNG_MIN, rest_max=REST_MAX,
            sec_min=SEC_MIN, term_empty_max=TERM_EMPTY_MAX,
            short_intro_caps=dict(SHORT_INTRO_CAPS),
        ),
        raw_counts=dict(raw_counts),
        filtered_counts={k: len(v) for k, v in pools.items()},
        src_mix=dict(Counter(r["src"] for r in cond)),
        replay_src_mix=dict(Counter(r["src"] for r in replay)),
        buckets={str(b): sum(r["bucket"] == b for r in cond) for b in BUCKETS},
        languages=dict(Counter(r.get("language", "unknown") for r in cond)),
        mean_mrep=fmean(r["mrep"] for r in cond),
        mean_vocal_sung_pct=fmean(r["vocal_sung_pct"] for r in cond),
        mean_max_rest=fmean(r["max_consec_sung_rest"] for r in cond),
        seen_outro_rate=fmean(r["seen_outro"] for r in cond),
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
    parser.add_argument("--clean-mix-dir", type=Path, default=CLEAN_MIX_SRC)
    parser.add_argument("--clean-bo6-dir", type=Path, default=CLEAN_BO6)
    parser.add_argument("--out-dir", type=Path, default=CLEAN_V7)
    parser.add_argument("--prompts-path", type=Path, default=PROMPTS)
    parser.add_argument("--replay-ratio", type=float, default=REPLAY_RATIO)
    args = parser.parse_args()
    summary = build(args.clean_mix_dir, args.clean_bo6_dir, args.out_dir, args.prompts_path, args.replay_ratio)
    print(utc(), "BUILT", args.out_dir, summary, flush=True)


if __name__ == "__main__":
    main()
