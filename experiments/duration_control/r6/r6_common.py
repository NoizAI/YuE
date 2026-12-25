"""Paths and metrics shared by R6 generation, training and evaluation."""
import math
import os
import re
import sys
import unicodedata
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = Path(__file__).resolve().parents[4]
OUT = EXP / "r6"
DATA = OUT / "data"
RUNS = OUT / "runs"
PROMPTS = HERE.parent / "r2" / "eval_prompts_v2.json"
CLEAN_MIX_SRC = EXP / "r5/data/clean_mix"
BUCKETS = (45, 75, 105, 150, 210, 270)
SEED = 20261225

# Older rounds register their own imports. Keep a single, predictable search order.
_paths = [str(p) for p in (EXP / "YuE/src", HERE, HERE.parent / "r5", HERE.parent / "r4",
                           HERE.parent / "r2", HERE.parent)]
sys.path[:0] = _paths
from r5_common import Progress as _Progress, append, read, save, utc, rows, write_rows
from r2_prompts import key as _lyrics_key
from r4_lyric_eval import units as _units

sys.path[:] = list(dict.fromkeys(_paths + sys.path))


class Progress(_Progress):
    def __init__(self, stage, total, unit="songs", initial=0, path=None):
        super().__init__(stage, total, unit, initial, path or OUT / "progress.json")


def save_text(path, text):
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def norm_lyrics_key(text):
    return _lyrics_key(unicodedata.normalize("NFKC", text).strip())


# Keep the existing Base Bo4 audit's bar expansion, credit handling and LCS thresholds.
_CHORD = re.compile(r'"[^"]*"')
_PITCH = re.compile(r"[A-Ga-g]")


def bar_density(abc):
    bars = sung = 0
    for line in re.findall(r"^V: Vocal\n(?:(?:M|K):[^\n]+\n)*([^\n]+)", abc or "", re.M):
        for raw in line.rstrip("|").split("|"):
            bar = raw.strip()
            if not bar:
                continue
            rest = re.fullmatch(r"Z(\d+)", bar)
            bars += int(rest[1]) if rest else 1
            if not rest and _PITCH.search(_CHORD.sub("", bar)):
                sung += 1
    return bars, sung, sung / bars if bars else 0.0


def strip_credits(text):
    text = re.sub(r"(?:作?[词曲编制]{1,2}\s*(?:作?[词曲编制]{1,2}\s*)*"
                  r"(?:李宗盛|杨洁|刘仁|刘雨昕|初音乐|杨栋梁)?\s*)+", "", text or "")
    text = re.sub(r"字幕志愿者\s*\S*", "", text)
    text = re.sub(r"优优独播剧场.*", "", text)
    return re.sub(r"Zither\s+Harp", "", text, flags=re.I).strip()


def units(text, lang):
    return _units(text or "", lang)


def lcs_len(a, b):
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b, 1):
            cur.append(prev[j-1] + 1 if x == y else max(cur[-1], prev[j]))
        prev = cur
    return prev[-1]


def line_hit(line_units, hyp_units):
    if not line_units:
        return None
    threshold = 1.0 if len(line_units) <= 2 else 0.6
    return int(lcs_len(line_units, hyp_units) / len(line_units) >= threshold)


def lyric_coverage(prompt, transcript, lang):
    clean = strip_credits(transcript)
    ref, hyp = units(prompt["lyrics"], lang), units(clean, lang)
    lines = [units(s.strip(), lang) for s in prompt["lyrics"].splitlines()
             if s.strip() and not s.strip().startswith("[")]
    lines = [line for line in lines if line]
    return dict(lyric_recall=lcs_len(ref, hyp) / len(ref) if ref else None,
                first_line_hit=line_hit(lines[0] if lines else [], hyp),
                last_line_hit=line_hit(lines[-1] if lines else [], hyp),
                ref_len=len(ref), hyp_len=len(hyp), clean_transcript=clean)


def bo_penalty(p, r):
    if not r.get("abc_valid") or r.get("truncated") or r.get("T_abc") is None:
        return 1e6
    err_s = abs(r["T_abc"] - p["target_s"])
    rest = r.get("max_consec_sung_rest") or 0
    sung = r.get("vocal_sung_pct") or 0.0
    mrep = r.get("motif_repetition") or 0.0
    sec = r.get("section_alignment")
    sec_pen = 0.0 if sec is None or sec >= 0.99 else 2.0
    nll = r.get("mean_base_nll")
    nll_pen = (0.5 * nll) if nll is not None and math.isfinite(nll) else 0.0
    return (
        err_s * 2.0
        + max(0, rest - 3) * 3.0
        + max(0.0, 0.50 - sung) * 25.0
        + max(0.0, mrep - 0.65) * 15.0
        + (0.0 if r.get("seen_outro") else 1.5)
        + sec_pen
        + nll_pen
    )
