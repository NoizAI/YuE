"""Paths, independent eval seeds, strict 1x BPM & lyric-aware helpers for R10 (Guard-v8)."""
import hashlib
import math
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = Path(__file__).resolve().parents[4]
OUT = EXP / "r10"
DATA = OUT / "data"
SHARDS = DATA / "shards"
CLEAN_V10 = DATA / "clean_modern_v10"
RUNS = OUT / "runs"

R9_SHARDS = EXP / "r9/data/shards"
R9_MODERN_PROMPTS = EXP / "r9/data/modern_prompts_v9.jsonl"
R9_A_CKPT = EXP / "r9/runs/R9-A/checkpoints/epoch2"
CLEAN_MIX_SRC = EXP / "r5/data/clean_mix"
CLEAN_BO6 = EXP / "r6/data/clean_bo6"
CLEAN_V8 = EXP / "r8/data/clean_unclocked_v8"

_paths = [
    str(p)
    for p in (
        EXP / "YuE/src",
        HERE,
        HERE.parent / "r9",
        HERE.parent / "r8",
        HERE.parent / "r7",
        HERE.parent / "r6",
        HERE.parent / "r5",
        HERE.parent / "r4",
        HERE.parent / "r2",
        HERE.parent,
    )
]
sys.path[:0] = _paths

from r9_common import (  # noqa: E402,F401
    BUCKETS,
    PROMPTS,
    SEED,
    Progress,
    abc_bpm,
    abc_meter,
    append,
    bar_density,
    bpm_matches,
    est_syllables_multi,
    has_consec_interlude,
    has_midsong_intro,
    is_clean_modern_qq,
    is_natural_end,
    leading_intro_bars,
    lyric_coverage,
    meter_matches,
    missing_sung_sections,
    norm_lyrics_key,
    note_syl_ratio,
    parse_prompt_bpm,
    parse_prompt_meter,
    read,
    rows,
    save,
    save_text,
    script_consistent,
    section_list,
    utc,
    vocal_note_count,
    write_rows,
)

_CHORD = re.compile(r'"[^"]*"')
_NOTE_OR_TIE = re.compile(r"[A-Ga-g][',]*\d*(-)?")
LOCKABLE_METERS = frozenset(("4/4", "3/4", "6/8", "2/4", "5/4", "12/8"))


def independent_seed(prompt_id: str, base: int = 831001) -> int:
    """Deterministic per-song seed eliminating correlated RNG rolls across eval prompts."""
    h = hashlib.sha256(prompt_id.encode("utf-8")).digest()
    return base + (int.from_bytes(h[:4], "little") % 900000)


def with_independent_seeds(panel):
    return [dict(p, seed=independent_seed(p["id"]), orig_seed=p.get("seed")) for p in panel]


def bpm_1x_matches(style, abc, tol=0.14):
    req = parse_prompt_bpm(style)
    if not req:
        return True
    got = abc_bpm(abc)
    if not got:
        return False
    return abs(got - req) / req <= tol


def bpm_v10_matches(style, abc, tol=0.14):
    """Strict 1x BPM for normal [70, 155] targets; allow 0.5x/2x only for extreme tempos."""
    req = parse_prompt_bpm(style)
    if not req:
        return True
    if 70 <= req <= 155:
        return bpm_1x_matches(style, abc, tol=tol)
    return bpm_matches(style, abc, tol=tol)


def bpm_1x_err_pct(style, abc):
    req = parse_prompt_bpm(style)
    got = abc_bpm(abc)
    if not req or not got:
        return None
    return 100.0 * abs(got - req) / req


def is_lyric_feasible(prompt, max_syl_per_s=2.1):
    lyrics = prompt.get("lyrics") or ""
    tgt = max(1.0, float(prompt.get("target_s") or 1.0))
    return (est_syllables_multi(lyrics) / tgt) <= max_syl_per_s


def vocal_notes_in_line(line, prev_tied=False):
    """Count distinct pitched vocal noteheads in one ABC music line, preserving ties."""
    clean = _CHORD.sub("", line or "")
    added = 0
    for m in _NOTE_OR_TIE.finditer(clean):
        if not prev_tied:
            added += 1
        prev_tied = bool(m.group(1))
    return added, prev_tied


def aesthetic_bo_score_v10(prompt, row):
    """Bo4 selector: duration + Base NLL + lyric completeness + strict 1x BPM + meter + hooks."""
    if not row.get("abc_valid") or row.get("truncated") or row.get("T_abc") is None:
        return 1e6
    abc = row.get("stripped_abc") or ""
    style = prompt.get("style") or ""
    lyrics = prompt.get("lyrics") or ""
    err_s = abs(float(row["T_abc"]) - float(prompt["target_s"]))
    mrep = float(row.get("motif_repetition") or 0.0)
    sung = float(row.get("vocal_sung_pct") or 0.0)
    rest = int(row.get("max_consec_sung_rest") or 0)
    ratio = row.get("note_syl_ratio")
    if ratio is None:
        ratio = note_syl_ratio(lyrics, abc)
    ratio = float(ratio)
    nll = row.get("mean_base_nll")
    nll_v = float(nll) if (nll is not None and math.isfinite(nll)) else 0.3
    if bpm_1x_matches(style, abc):
        bpm_pen = 0.0
    elif bpm_matches(style, abc):
        bpm_pen = 2.5
    else:
        bpm_pen = 7.0
    return (
        err_s * 1.5
        + nll_v * 1.5
        + max(0.0, 0.88 - ratio) * 28.0
        + max(0.0, ratio - 1.85) * 6.0
        + max(0.0, mrep - 0.50) * 16.0
        + max(0.0, 0.54 - sung) * 20.0
        + max(0, rest - 3) * 3.0
        + (0.0 if meter_matches(style, abc) else 10.0)
        + bpm_pen
        + (10.0 if has_midsong_intro(abc) else 0.0)
        + (8.0 if has_consec_interlude(abc) else 0.0)
        + (8.0 if missing_sung_sections(lyrics, abc) else 0.0)
        + (0.0 if row.get("seen_outro") else 2.0)
        - (1.5 if is_natural_end(row) else 0.0)
    )


sys.path[:] = list(dict.fromkeys(_paths + sys.path))
