"""Paths and aesthetic/fidelity helpers for R9 (modern prompts + taste-preserving LoRA)."""
import math
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = Path(__file__).resolve().parents[4]
OUT = EXP / "r9"
DATA = OUT / "data"
SHARDS = DATA / "shards"
PROMPT_BATCHES = DATA / "prompt_batches"
MODERN_PROMPTS = DATA / "modern_prompts_v9.jsonl"
CLEAN_V9 = DATA / "clean_modern_v9"
RUNS = OUT / "runs"

CLEAN_MIX_SRC = EXP / "r5/data/clean_mix"
CLEAN_BO6 = EXP / "r6/data/clean_bo6"
CLEAN_V8 = EXP / "r8/data/clean_unclocked_v8"

_paths = [
    str(p)
    for p in (
        EXP / "YuE/src",
        HERE,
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

from r8_common import (  # noqa: E402,F401
    BUCKETS,
    PROMPTS,
    SEED,
    Progress,
    append,
    bar_density,
    est_syllables_multi,
    has_consec_interlude,
    has_midsong_intro,
    is_natural_end,
    leading_intro_bars,
    lyric_coverage,
    missing_sung_sections,
    norm_lyrics_key,
    note_syl_ratio,
    read,
    rows,
    save,
    save_text,
    section_list,
    utc,
    vocal_note_count,
    write_rows,
)

_PROMPT_BPM = re.compile(r"\b(\d{2,3})\s*BPM\b", re.I)
_PROMPT_METER = re.compile(r"\b(2/4|3/4|4/4|5/4|6/8|7/8|12/8)\b")
_ABC_BPM = re.compile(r"^Q:1/4=(\d+)", re.M)
_ABC_METER = re.compile(r"^M:([^\n]+)", re.M)

_BAD_QQ_KEYWORDS = (
    "opera",
    "classical",
    "traditional",
    "country violin",
    "schlager",
    "march",
    "polka",
    "nursery",
    "hymn",
    "liturgical",
    "thenswitching",
)
_MOJIBAKE_RE = re.compile(r"[\ufffd]|[\u00c2-\u00c3][\u0080-\u00bf]|虼|颏")
_CJK_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf]")
_KANA_RE = re.compile(r"[\u3040-\u30ff]")
_HANGUL_RE = re.compile(r"[\uac00-\ud7af]")
_LATIN_RE = re.compile(r"[A-Za-z]")


def parse_prompt_bpm(style):
    m = _PROMPT_BPM.search(style or "")
    return int(m.group(1)) if m else None


def parse_prompt_meter(style):
    m = _PROMPT_METER.search(style or "")
    return m.group(1) if m else None


def abc_bpm(abc):
    m = _ABC_BPM.search(abc or "")
    return int(m.group(1)) if m else None


def abc_meter(abc):
    m = _ABC_METER.search(abc or "")
    return m.group(1).strip() if m else None


def meter_matches(style, abc):
    req = parse_prompt_meter(style)
    if not req:
        return True
    got = abc_meter(abc)
    if not got:
        return False
    if req == got:
        return True
    if req == "3/4" and got == "6/8":
        return True
    if req == "6/8" and got in ("3/4", "12/8"):
        return True
    return False


def bpm_matches(style, abc, tol=0.14):
    req = parse_prompt_bpm(style)
    if not req:
        return True
    got = abc_bpm(abc)
    if not got:
        return False
    return any(abs(got - target) / target <= tol for target in (req, req * 2.0, req * 0.5))


def script_consistent(language, lyrics):
    text = re.sub(r"\[[^\]]+\]|\([^)]*\)", "", lyrics or "")
    if _MOJIBAKE_RE.search(text):
        return False
    lang = (language or "").strip().lower()
    has_cjk = bool(_CJK_RE.search(text))
    has_kana = bool(_KANA_RE.search(text))
    has_hangul = bool(_HANGUL_RE.search(text))
    has_latin = bool(_LATIN_RE.search(text))
    if lang in ("mandarin", "cantonese", "hokkien", "hakka", "chinese"):
        return has_cjk and not has_hangul
    if lang == "japanese":
        return (has_kana or has_cjk) and not has_hangul
    if lang == "korean":
        return has_hangul
    if lang in ("english", "spanish", "french", "german", "italian", "portuguese", "swedish"):
        return has_latin and not has_cjk and not has_hangul
    return True


def is_clean_modern_qq(row):
    style = (row.get("style") or "") + " " + (row.get("genre") or "")
    sl = style.lower()
    if any(kw in sl for kw in _BAD_QQ_KEYWORDS):
        return False
    if _MOJIBAKE_RE.search(style) or _MOJIBAKE_RE.search(row.get("lyrics") or ""):
        return False
    if not script_consistent(row.get("language"), row.get("lyrics")):
        return False
    first_nonempty = next((ln.strip() for ln in (row.get("lyrics") or "").splitlines() if ln.strip()), "")
    if first_nonempty.lower() == "intro":
        return False
    return True


def aesthetic_bo_score_v9(prompt, row):
    """Aesthetic-preserving Bo4 selector: NO anti-hook penalty for mrep <= 0.52."""
    if not row.get("abc_valid") or row.get("truncated") or row.get("T_abc") is None:
        return 1e6
    abc = row.get("stripped_abc") or ""
    style = prompt.get("style") or ""
    lyrics = prompt.get("lyrics") or ""
    err_s = abs(float(row["T_abc"]) - float(prompt["target_s"]))
    mrep = float(row.get("motif_repetition") or 0.0)
    sung = float(row.get("vocal_sung_pct") or 0.0)
    rest = int(row.get("max_consec_sung_rest") or 0)
    nll = row.get("mean_base_nll")
    nll_v = float(nll) if (nll is not None and math.isfinite(nll)) else 0.3
    return (
        err_s * 1.5
        + nll_v * 1.5
        + max(0.0, mrep - 0.52) * 12.0
        + max(0.0, 0.52 - sung) * 20.0
        + max(0, rest - 3) * 3.0
        + (0.0 if meter_matches(style, abc) else 8.0)
        + (0.0 if bpm_matches(style, abc) else 6.0)
        + (10.0 if has_midsong_intro(abc) else 0.0)
        + (8.0 if has_consec_interlude(abc) else 0.0)
        + (8.0 if missing_sung_sections(lyrics, abc) else 0.0)
        + (0.0 if row.get("seen_outro") else 2.0)
        - (1.5 if is_natural_end(row) else 0.0)
    )


sys.path[:] = list(dict.fromkeys(_paths + sys.path))
