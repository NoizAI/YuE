"""Paths and shared quality helpers for R8 (Guard-v7 + clean_unclocked_v8 + N1-T4)."""
import re
import sys
import unicodedata
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = Path(__file__).resolve().parents[4]
OUT = EXP / "r8"
DATA = OUT / "data"
SHARDS = DATA / "shards"
CLEAN_V8 = DATA / "clean_unclocked_v8"
RUNS = OUT / "runs"
CLEAN_BO6 = EXP / "r6/data/clean_bo6"
CLEAN_MIX_SRC = EXP / "r5/data/clean_mix"

_paths = [
    str(p)
    for p in (
        EXP / "YuE/src",
        HERE,
        HERE.parent / "r7",
        HERE.parent / "r6",
        HERE.parent / "r5",
        HERE.parent / "r4",
        HERE.parent / "r2",
        HERE.parent,
    )
]
sys.path[:0] = _paths

from r6_common import (  # noqa: E402,F401
    BUCKETS,
    PROMPTS,
    SEED,
    Progress,
    append,
    bar_density,
    lyric_coverage,
    norm_lyrics_key,
    read,
    rows,
    save,
    save_text,
    utc,
    write_rows,
)
from r4_guard import SUNG  # noqa: E402

_SEC_HDR = re.compile(r"^%(?:\s+\[left=\d+q\])?\s+([A-Za-z-]+)\b", re.M)
_LYR_HDR = re.compile(r"\[\s*([a-zA-Z-]+)\s*\]")
_CHORD = re.compile(r'"[^"]*"')
_NOTE_OR_TIE = re.compile(r"[A-Ga-g][',]*\d*(-)?")
_LATIN_WORD = re.compile(r"[a-z]+")


def section_list(abc):
    return [s.lower().replace("prechorus", "pre-chorus") for s in _SEC_HDR.findall(abc or "")]


def has_midsong_intro(abc):
    secs = section_list(abc)
    return any(s == "intro" for s in secs[1:])


def has_consec_interlude(abc):
    secs = section_list(abc)
    for i in range(len(secs) - 1):
        if secs[i] in ("interlude", "instrumental") and secs[i + 1] in ("interlude", "instrumental"):
            return True
    return False


def missing_sung_sections(lyrics, abc):
    req = {s.lower().replace("prechorus", "pre-chorus") for s in _LYR_HDR.findall(lyrics or "")} & SUNG
    got = set(section_list(abc)) & SUNG
    return bool(req - got)


def leading_intro_bars(abc):
    secs = re.split(r"(?m)^% ", abc or "")
    if len(secs) < 2:
        return 0
    first = secs[1]
    if not first.lower().startswith("intro"):
        return 0
    bars, _, _ = bar_density(first)
    return bars


def vocal_note_count(abc):
    count = 0
    prev_tied = False
    for line in re.findall(r"^V: Vocal\n(?:(?:M|K):[^\n]+\n)*([^\n]+)", abc or "", re.M):
        clean = _CHORD.sub("", line)
        for m in _NOTE_OR_TIE.finditer(clean):
            if not prev_tied:
                count += 1
            prev_tied = bool(m.group(1))
    return count


def est_syllables_multi(lyrics):
    """Multilingual syllable estimate: CJK/Kana/Hangul chars=1, Latin words=1.35."""
    s = unicodedata.normalize("NFKC", lyrics or "").casefold()
    s = re.sub(r"\[[^\]]+\]|\([^)]*\)", "", s)
    cjk = sum(
        1
        for c in s
        if (
            "\u4e00" <= c <= "\u9fff"
            or "\u3400" <= c <= "\u4dbf"
            or "\u3040" <= c <= "\u30ff"
            or "\uac00" <= c <= "\ud7af"
        )
    )
    latin = _LATIN_WORD.findall(re.sub("['’]", "", s))
    return max(1, cjk + round(1.35 * len(latin)))


def note_syl_ratio(lyrics, abc):
    return vocal_note_count(abc) / est_syllables_multi(lyrics)


def is_natural_end(row):
    return row.get("end_reason") == "sampled_abc_end" and row.get("outro_source") != "injected"


sys.path[:] = list(dict.fromkeys(_paths + sys.path))
