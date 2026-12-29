"""Shared paths, Guard-v9 structural metrics, seconds-cue helpers, and R11 product KPIs."""
from __future__ import annotations

import math
import re
import sys
from pathlib import Path
from statistics import fmean, median

HERE = Path(__file__).resolve().parent
EXP = Path(__file__).resolve().parents[4]
OUT = EXP / "r11"
DATA = OUT / "data"
SHARDS = DATA / "shards"
CLEAN_V11 = DATA / "clean_natural_v11"
RUNS = OUT / "runs"

R9_A_CKPT = EXP / "r9/runs/R9-A/checkpoints/epoch2"
R10_C_CKPT = EXP / "r10/runs/R10-C/checkpoints/epoch1"
R9_MODERN_PROMPTS = EXP / "r9/data/modern_prompts_v9.jsonl"
R9_SHARDS = EXP / "r9/data/shards"
R10_SHARDS = EXP / "r10/data/shards"
CLEAN_MIX_SRC = EXP / "r5/data/clean_mix"
CLEAN_V8 = EXP / "r8/data/clean_unclocked_v8"
CLEAN_V10 = EXP / "r10/data/clean_modern_v10"

_paths = [
    str(p)
    for p in (
        EXP / "YuE/src",
        HERE,
        HERE.parent / "r10",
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

from r10_common import (  # noqa: E402,F401
    BUCKETS,
    LOCKABLE_METERS,
    PROMPTS,
    SEED,
    Progress,
    abc_bpm,
    abc_meter,
    append,
    bar_density,
    bpm_1x_err_pct,
    bpm_1x_matches,
    bpm_matches,
    bpm_v10_matches,
    est_syllables_multi,
    has_consec_interlude,
    has_midsong_intro,
    independent_seed,
    is_clean_modern_qq,
    is_lyric_feasible,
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
    vocal_notes_in_line,
    with_independent_seeds,
    write_rows,
)
from r4_guard import SUNG  # noqa: E402

_CHORD_QUOTES = re.compile(r'"[^"]*"')
_PITCH = re.compile(r"[A-Ga-g]")
_LYR_HDR = re.compile(r"\[\s*([a-zA-Z-]+)\s*\]")
_SEC_BLOCK = re.compile(r"(?m)^%(?:\s+\[left=\d+[qs]\])?\s+([A-Za-z-]+)\b")

# Unified R11 seconds-progress cue patterns (shared across train/eval/strip).
R11_INLINE_RE = re.compile(r"^% \[left=\d+s\] +", re.M)
R11_STANDALONE_RE = re.compile(r"^% \[left=\d+s\][ \t]*(?:\r?\n|$)", re.M)
R11_TERMINAL_RE = re.compile(r"^% \[left=\d+s\][ \t]*(?:\r?\n)?\Z", re.M)
R11_ANY_CUE_RE = re.compile(r"% \[(?:budget: |left=)\d+[qs]\]")


def quantize_left_s(rem_s: float) -> int:
    """Quantize remaining seconds cleanly: 5s grid above 20s, 1s grid at/below 20s."""
    r = max(0.0, float(rem_s))
    if r > 20.0:
        return int(round(r / 5.0) * 5)
    return int(round(r))


def format_section_cue(rem_s: float) -> str:
    return f" [left={quantize_left_s(rem_s)}s]"


def format_closing_cue(rem_s: float) -> str:
    return f"% [left={quantize_left_s(rem_s)}s]\n"


def strip_r11_annotations(text: str) -> str:
    """Remove R11 seconds-progress cues while preserving native ABC line semantics."""
    import duration_planner as dp

    clean = R11_INLINE_RE.sub("% ", R11_STANDALONE_RE.sub("", text or ""))
    after = dp.parse_abc(clean)
    if clean != (text or ""):
        before = dp.parse_abc(R11_INLINE_RE.sub("% ", R11_STANDALONE_RE.sub("", R11_TERMINAL_RE.sub("", text))))
        if (before.voices, before.unit, before.bpm) != (after.voices, after.unit, after.bpm):
            raise dp.AbcError("R11 cue removal changed native music")
    return clean


def strip_r11_text_only(text: str) -> str:
    return R11_INLINE_RE.sub("% ", R11_STANDALONE_RE.sub("", text or ""))


def sec_after_outro(abc: str | None) -> bool:
    secs = section_list(abc)
    if "outro" not in secs:
        return False
    return secs.index("outro") < len(secs) - 1


def interlude_count(abc: str | None) -> int:
    return sum(1 for s in section_list(abc) if s in ("interlude", "instrumental"))


def last_bar_has_vocal(abc: str | None) -> bool:
    """Return True if the very last non-empty measure of V: Vocal contains a pitched note."""
    vlines = re.findall(r"^V: Vocal\n(?:(?:M|K):[^\n]+\n)*([^\n]+)", abc or "", re.M)
    if not vlines:
        return False
    bars = [b.strip() for b in vlines[-1].rstrip("|").split("|") if b.strip()]
    if not bars:
        return False
    last = bars[-1]
    if re.fullmatch(r"Z\d*", last):
        return False
    return bool(_PITCH.search(_CHORD_QUOTES.sub("", last)))


def outro_stats(abc: str | None) -> dict:
    """Measure outro presence, bar count, vocal bar count, and post-outro restarts."""
    text = abc or ""
    secs = section_list(text)
    has_outro = "outro" in secs
    sao = has_outro and secs.index("outro") < len(secs) - 1
    if not has_outro:
        return {"has_outro": False, "outro_bars": 0, "outro_vocal_bars": 0, "sec_after_outro": False}
    parts = list(_SEC_BLOCK.finditer(text))
    outro_bars = outro_vocal_bars = 0
    for idx, m in enumerate(parts):
        if m.group(1).lower().replace("prechorus", "pre-chorus") != "outro":
            continue
        start = m.end()
        end = parts[idx + 1].start() if idx + 1 < len(parts) else len(text)
        block = text[start:end]
        for line in re.findall(r"^V: Vocal\n(?:(?:M|K):[^\n]+\n)*([^\n]+)", block, re.M):
            for raw in line.rstrip("|").split("|"):
                bar = raw.strip()
                if not bar:
                    continue
                zm = re.fullmatch(r"Z(\d+)", bar)
                if zm:
                    outro_bars += int(zm.group(1))
                else:
                    outro_bars += 1
                    if _PITCH.search(_CHORD_QUOTES.sub("", bar)):
                        outro_vocal_bars += 1
    return {
        "has_outro": True,
        "outro_bars": outro_bars,
        "outro_vocal_bars": outro_vocal_bars,
        "sec_after_outro": sao,
    }


def max_consec_repeat_blocks(abc: str | None) -> int:
    """Max consecutive identical (Vocal line, Ins line) pairs in an ABC score."""
    pairs = re.findall(
        r"^V: Vocal\n(?:(?:M|K):[^\n]+\n)*([^\n]+)\nV: Ins\n(?:(?:M|K):[^\n]+\n)*([^\n]+)",
        abc or "",
        re.M,
    )
    if not pairs:
        return 0
    best = cur = 0
    prev = None
    for v, ins in pairs:
        key = (re.sub(r"\s+", "", v), re.sub(r"\s+", "", ins))
        if key == prev:
            cur += 1
        else:
            prev = key
            cur = 1
        if cur > best:
            best = cur
    return best


def raw_lyric_sung_sections(lyrics: str | None) -> list[str]:
    return [
        norm for s in _LYR_HDR.findall(lyrics or "")
        if (norm := s.lower().replace("prechorus", "pre-chorus")) in SUNG
    ]


def collapsed_lyric_sung_sections(lyrics: str | None) -> list[str]:
    out: list[str] = []
    for s in raw_lyric_sung_sections(lyrics):
        if not out or out[-1] != s:
            out.append(s)
    return out


def excess_sung_sections(lyrics: str | None, abc: str | None) -> int:
    raw = raw_lyric_sung_sections(lyrics)
    col = collapsed_lyric_sung_sections(lyrics)
    abc_sung = [s for s in section_list(abc) if s in SUNG]
    allowed = max(len(raw), len(col) + 1)
    return max(0, len(abc_sung) - allowed)


def is_strict_natural_end(row: dict, abc: str | None = None) -> bool:
    """GPT P1 #10 strict natural-end gate: explicit sampled EOS + natural outro + zero restarts."""
    if row.get("end_reason") != "sampled_abc_end":
        return False
    if row.get("outro_source") != "natural":
        return False
    if row.get("truncated") or row.get("guard_error"):
        return False
    text = abc if abc is not None else (row.get("stripped_abc") or "")
    if not text:
        return False
    if sec_after_outro(text) or last_bar_has_vocal(text):
        return False
    return True


def t4_frame_limits_v11(t_abc_s: float, target_s: float | None = None) -> tuple[int, int]:
    """GPT P1 #12 product-contract anchored Stage-2 T4 frame window at 25 Hz."""
    t = float(t_abc_s)
    lo = t - min(6.0, 0.05 * t)
    hi = t + min(8.0, 0.06 * t)
    if target_s is not None:
        tgt = float(target_s)
        tol = max(6.0, 0.06 * tgt)
        lo = max(lo, min(t - 3.0, tgt - tol))
        hi = min(hi, max(t + 3.0, tgt + tol))
    if hi <= lo:
        hi = lo + 0.5
    return math.ceil((48000 * lo + 64) / 1920), math.floor((48000 * hi + 64) / 1920)


def aesthetic_bo_score_v11(prompt: dict, row: dict) -> float:
    """Structure-first Bo selector with explicit duration-feasibility tier gate (GPT P1 #11)."""
    if not row.get("abc_valid") or row.get("truncated") or row.get("T_abc") is None:
        return 2e6
    abc = row.get("stripped_abc") or ""
    style = prompt.get("style") or ""
    lyrics = prompt.get("lyrics") or ""
    tgt = float(prompt["target_s"])
    err_s = abs(float(row["T_abc"]) - tgt)
    tol_s = max(5.0, 0.05 * tgt)
    tier = 0 if err_s <= tol_s else 1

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

    os_info = outro_stats(abc)
    ic = interlude_count(abc)
    rep_blocks = max_consec_repeat_blocks(abc)
    end_pen = 0.0 if row.get("end_reason") == "sampled_abc_end" else 14.0
    outro_pen = 0.0 if os_info["has_outro"] else 12.0
    if os_info["has_outro"] and row.get("outro_source") == "injected":
        outro_pen += 3.0
    if os_info["outro_vocal_bars"] >= 3:
        outro_pen += 10.0

    score = (
        0.35 * err_s
        + 2.5 * max(0.0, err_s - 3.5)
        + 1.2 * nll_v
        + max(0.0, 0.88 - ratio) * 28.0
        + max(0.0, ratio - 1.85) * 5.0
        + max(0.0, mrep - 0.48) * 18.0
        + max(0.0, 0.54 - sung) * 18.0
        + max(0, rest - 3) * 3.0
        + (0.0 if meter_matches(style, abc) else 10.0)
        + bpm_pen
        + (60.0 if os_info["sec_after_outro"] else 0.0)
        + (18.0 if last_bar_has_vocal(abc) else 0.0)
        + end_pen
        + outro_pen
        + (12.0 if (ic >= 3 or rep_blocks >= 2) else 0.0)
        + 4.0 * excess_sung_sections(lyrics, abc)
        + (10.0 if has_midsong_intro(abc) else 0.0)
        + (8.0 if has_consec_interlude(abc) else 0.0)
        + (8.0 if missing_sung_sections(lyrics, abc) else 0.0)
    )
    return float(tier * 1000.0 + score)


def product_metrics(selected: list[dict], renders: list[dict], cov: list[dict] | None = None) -> dict:
    """Compute the 4 product-level KPIs requested by product review."""
    r_by_id = {r["id"]: r for r in (renders or []) if r.get("rendered")}
    c_by_id = {r["id"]: r for r in (cov or []) if isinstance(r, dict) and "id" in r}
    nat_ok = lyr_ok = rep_ok = eff_ok = 0
    zh_cers, zh_cers_no04, en_wers = [], [], []
    n_rend = 0
    for s in selected:
        sid = s["id"]
        if sid not in r_by_id:
            continue
        n_rend += 1
        r = r_by_id[sid]
        c = c_by_id.get(sid, {})
        abc = s.get("stripped_abc") or ""
        t_aud = r.get("T_audio") if r.get("T_audio") is not None else r.get("audio_s")
        tgt = float(s["target_s"])
        dur_ok = (t_aud is not None) and (abs(float(t_aud) - tgt) <= max(5.0, 0.05 * tgt))
        t4_end = r.get("t4_end_reason") or r.get("end_reason")
        is_nat = (
            bool(s.get("abc_valid"))
            and s.get("end_reason") == "sampled_abc_end"
            and not sec_after_outro(abc)
            and not last_bar_has_vocal(abc)
            and t4_end == "sampled_music_end"
        )
        recall = c.get("lyric_recall")
        last_hit = c.get("last_line_hit")
        is_lyr = (
            (s.get("note_syl_ratio") or 0.0) >= 0.85
            and (recall is None or float(recall) >= 0.78)
            and (last_hit is None or int(last_hit) == 1)
            and not s.get("missing_sung_sections")
        )
        is_rep = (
            float(s.get("motif_repetition") or 0.0) <= 0.55
            and interlude_count(abc) <= 2
            and max_consec_repeat_blocks(abc) < 2
            and not sec_after_outro(abc)
        )
        nat_ok += int(is_nat)
        lyr_ok += int(is_lyr)
        rep_ok += int(is_rep)
        eff_ok += int(dur_ok and is_nat and is_lyr and is_rep)

        cer = c.get("cer_clean")
        wer = c.get("wer_clean")
        if cer is not None and math.isfinite(float(cer)):
            zh_cers.append(float(cer))
            if sid != "story-1-Mandarin-75":
                zh_cers_no04.append(float(cer))
        if wer is not None and math.isfinite(float(wer)):
            en_wers.append(float(wer))

    denom = max(1, n_rend)
    return {
        "n_rendered": n_rend,
        "natural_end_rate": nat_ok / denom,
        "lyric_complete_rate": lyr_ok / denom,
        "no_excess_repeat_rate": rep_ok / denom,
        "effective_pass_rate": eff_ok / denom,
        "zh_cer_mean": fmean(zh_cers) if zh_cers else None,
        "zh_cer_median": median(zh_cers) if zh_cers else None,
        "zh_cer_mean_excl_04": fmean(zh_cers_no04) if zh_cers_no04 else None,
        "en_wer_mean": fmean(en_wers) if en_wers else None,
        "en_wer_median": median(en_wers) if en_wers else None,
    }


sys.path[:] = list(dict.fromkeys(_paths + sys.path))
