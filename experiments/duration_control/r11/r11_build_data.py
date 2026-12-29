"""Build clean_natural_v11: 100% strict natural-end (ZERO aligned_abc_end!) for R11."""
from __future__ import annotations

import argparse
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean

import r11_common  # noqa: F401
from r11_common import (
    BUCKETS,
    CLEAN_MIX_SRC,
    CLEAN_V8,
    CLEAN_V11,
    PROMPTS,
    R9_SHARDS,
    R10_SHARDS,
    SEED,
    SHARDS,
    bar_density,
    bpm_1x_matches,
    bpm_matches,
    bpm_v10_matches,
    has_consec_interlude,
    has_midsong_intro,
    interlude_count,
    is_clean_modern_qq,
    is_strict_natural_end,
    last_bar_has_vocal,
    leading_intro_bars,
    max_consec_repeat_blocks,
    meter_matches,
    missing_sung_sections,
    note_syl_ratio,
    rows,
    save,
    sec_after_outro,
    utc,
    write_rows,
)
from r11_protocol import annotate_r11
import duration_planner as dp
from r4_eval import audit
from r4_gen_data import bucket as duration_bucket
from r5_gen_data import vocal_quality
from r6_gen_bo_data import check_leaks, exclusions, identities

MREP_MAX = 0.45
SUNG_MIN = 0.54
REST_MAX = 3
SEC_MIN = 0.99
TERM_EMPTY_MAX = 1
RATIO_MIN = 0.85
RATIO_MAX = 2.2
MAX_INTERLUDES = 2
SHORT_INTRO_CAPS = ((55, 4), (90, 6))
REPLAY_RATIO = 0.30
WEIGHTS = (1.0, 3.0, 5.0, 6.0)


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
    # Normalize legacy R5/R8 natural rows that didn't explicitly persist end_reason/outro_source ONLY if not intervened!
    er = r.get("end_reason")
    osrc = r.get("outro_source")
    if er is None and src_tag == "qq_r5_nat":
        if r.get("intervention") or r.get("aligned_end"):
            return None
        er = "sampled_abc_end"
    if osrc is None and src_tag == "qq_r5_nat" and re.search(r"^% +outro\b", abc, re.I | re.M):
        osrc = "natural"
    check_row = dict(r, end_reason=er, outro_source=osrc, stripped_abc=abc)
    if not is_strict_natural_end(check_row, abc):
        return None
    if has_midsong_intro(abc) or has_consec_interlude(abc) or sec_after_outro(abc):
        return None
    if last_bar_has_vocal(abc) or missing_sung_sections(lyrics, abc):
        return None
    if interlude_count(abc) > MAX_INTERLUDES or max_consec_repeat_blocks(abc) >= 2:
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
    t_abc = float(r["T_abc"])
    target_s = int(round(float(r.get("target_s") or t_abc)))
    if abs(t_abc - target_s) > max(5.0, 0.05 * target_s):
        return None
    bucket = int(r.get("bucket", duration_bucket(target_s)))
    if bucket not in BUCKETS:
        return None
    m = audit(r, {"abc_valid": True, "stripped_abc": abc, "T_abc": t_abc, "bars": r.get("bars", bars)})
    vq = vocal_quality(abc)
    mrep = float(m.get("motif_repetition") or 0.0)
    sec = m.get("section_alignment")
    sec_val = float(sec) if sec is not None else 1.0
    rest = int(vq.get("max_consec_sung_rest") or 0)
    ib = leading_intro_bars(abc)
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
            "bpm_polished", "seed", "mean_base_nll",
        )
        if k in r
    }
    keep.setdefault("seed", SEED)
    keep.update(
        id=f"{src_tag}-{r['source_id']}-{bucket}",
        source_id=str(r["source_id"]),
        stripped_abc=abc,
        T_abc=t_abc,
        target_s=target_s,
        bucket=bucket,
        end_reason="sampled_abc_end",
        outro_source="natural",
        mrep=mrep,
        motif_repetition=mrep,
        vocal_sung_pct=float(pct),
        vocal_total_bars=bars,
        vocal_sung_bars=sung,
        max_consec_sung_rest=rest,
        section_alignment=sec_val,
        note_syl_ratio=round(rat, 3),
        intro_bars=int(ib),
        interlude_count=interlude_count(abc),
        max_consec_repeat_blocks=max_consec_repeat_blocks(abc),
        sec_after_outro=False,
        last_bar_has_vocal=False,
        seen_outro=True,
        meter_match=True,
        bpm_1x_match=bpm_1x_matches(style, abc),
        bpm_match=bpm_matches(style, abc),
        natural_end=True,
        src=src_tag,
        replay=False,
        roundtrip=True,
    )
    # Verify BOTH unclocked & clocked R11 roundtrip!
    try:
        annotate_r11(keep, WEIGHTS, clocked=False, replay=False, verify=True)
        annotate_r11(keep, WEIGHTS, clocked=True, replay=False, verify=True)
    except Exception:
        return None
    return keep


def build(num_shards=4, out_dir=CLEAN_V11):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    _, blocked = exclusions(CLEAN_MIX_SRC, PROMPTS)

    sources = []
    # 1. New R11 Guard-v9 strict natural-end modern shards.
    for k in range(num_shards):
        sp = SHARDS / f"shard_{k}.jsonl"
        if sp.exists():
            sources.extend(("modern_r11_nat", r) for r in rows(sp) if r.get("status") == "accepted")
    # 2. Existing R10 & R9 modern natural-end shards.
    for tag, sdir in (("modern_r10_nat", R10_SHARDS), ("modern_r9_nat", R9_SHARDS)):
        if sdir.exists():
            for sp in sorted(sdir.glob("shard_*.jsonl")):
                if "progress" in sp.name or "catalog" in sp.name:
                    continue
                sources.extend((tag, r) for r in rows(sp) if r.get("status") == "accepted")
    # 3. Existing R8 clean natural-end QQ rows.
    r8_tr = CLEAN_V8 / "train.jsonl"
    if r8_tr.exists():
        sources.extend(("qq_r8_nat", r) for r in rows(r8_tr) if not r.get("replay"))
    # 4. Existing R5 clean_mix natural-end QQ rows (large reserve for strict 100% natural-end!).
    r5_tr = CLEAN_MIX_SRC / "train.jsonl"
    if r5_tr.exists():
        sources.extend(("qq_r5_nat", r) for r in rows(r5_tr) if not r.get("replay"))

    raw_counts = Counter(t for t, _ in sources)
    accepted = []
    seen_key = set()
    for tag, r in sources:
        item = score_candidate(r, tag, blocked)
        if item is None:
            continue
        dedup = (str(item["source_id"]), int(item["bucket"]))
        if dedup in seen_key:
            continue
        seen_key.add(dedup)
        accepted.append(item)

    # Cap QQ share so modern stays >= 50-60% whenever enough modern rows exist!
    modern = [r for r in accepted if r["src"].startswith("modern_")]
    qq = [r for r in accepted if r["src"].startswith("qq_")]
    rng = random.Random(SEED + 31)
    rng.shuffle(modern)
    rng.shuffle(qq)
    max_qq = round(len(modern) * 0.80) if len(modern) >= 450 else len(qq)
    # Balance QQ picks toward sparse buckets (45s/75s/270s) and higher aesthetic quality.
    mod_by_b = Counter(r["bucket"] for r in modern)
    qq.sort(key=lambda r: (mod_by_b[r["bucket"]], r["mrep"], -int(r["bpm_1x_match"])))
    cond_all = modern + qq[:max_qq]

    # Split val (up to 240 rows, disjoint by source_id where possible) vs train.
    by_src = defaultdict(list)
    for r in cond_all:
        by_src[str(r["source_id"])].append(r)
    src_ids = sorted(by_src)
    rng.shuffle(src_ids)
    val_srcs = set(src_ids[:max(40, min(140, len(src_ids) // 8))])
    val = [r for sid in val_srcs for r in by_src[sid]][:240]
    val_ids = {str(r["source_id"]) for r in val}
    cond = [r for r in cond_all if str(r["source_id"]) not in val_ids]

    # 30% replay — 100% strict natural-end (GPT P1 #10)!
    n_rep = min(len(cond), round(len(cond) * REPLAY_RATIO / (1.0 - REPLAY_RATIO)))
    rep_pool = list(cond)
    rng.shuffle(rep_pool)
    rep_pool.sort(key=lambda r: (0 if r["src"].startswith("modern_") else 1, r["mrep"]))
    replay = [dict(r, id=f"{r['id']}-rep", replay=True, target_s=int(round(r["T_abc"]))) for r in rep_pool[:n_rep]]
    train = cond + replay
    rng.shuffle(train)

    assert all(is_strict_natural_end(r) for r in train), "found non-natural-end row in train!"
    assert all(is_strict_natural_end(r) for r in val), "found non-natural-end row in val!"
    modern_share = sum(1 for r in cond if r["src"].startswith("modern_")) / max(1, len(cond))
    cf_sources = sum(1 for sid, rs in by_src.items() if sid not in val_ids and len({r["bucket"] for r in rs}) >= 2)
    leaks = check_leaks(train + val, blocked)
    assert leaks["identity_overlap"] == 0, leaks

    write_rows(out_dir / "train.jsonl", train)
    write_rows(out_dir / "val.jsonl", val)
    summary = dict(
        utc=utc(),
        train=len(train),
        cond=len(cond),
        replay=len(replay),
        val=len(val),
        modern_share=modern_share,
        counterfactual_sources=cf_sources,
        unique_sources=len({str(r["source_id"]) for r in cond}),
        raw_counts=dict(raw_counts),
        src_mix=dict(Counter(r["src"] for r in cond)),
        replay_src_mix=dict(Counter(r["src"] for r in replay)),
        buckets=dict(sorted(Counter(str(r["bucket"]) for r in cond).items())),
        mean_mrep=fmean(r["mrep"] for r in cond),
        mean_note_syl_ratio=fmean(r["note_syl_ratio"] for r in cond),
        mean_vocal_sung_pct=fmean(r["vocal_sung_pct"] for r in cond),
        bpm_1x_match_rate=fmean(bool(r["bpm_1x_match"]) for r in cond),
        bpm_match_rate=fmean(bool(r["bpm_match"]) for r in cond),
        natural_end_rate=1.0,
        replay_natural_end_rate=1.0,
        aligned_abc_end_count=0,
        midsong_intro_count=0,
        consec_interlude_count=0,
        missing_sung_section_count=0,
        sec_after_outro_count=0,
        last_bar_has_vocal_count=0,
        meter_mismatch_count=0,
        seen_outro_rate=1.0,
        roundtrip_rate=1.0,
        zero_leakage=True,
        **leaks,
    )
    save(out_dir / "data_summary.json", summary)
    print(utc(), "CLEAN_NATURAL_V11_READY", summary, flush=True)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--num-shards", type=int, default=4)
    p.add_argument("--out-dir", type=Path, default=CLEAN_V11)
    a = p.parse_args()
    build(a.num_shards, a.out_dir)
