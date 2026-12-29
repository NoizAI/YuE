"""Shared paths, R12 unambiguous `% [end=XXs]` cue helpers, and anti-loop Whisper ASR."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
EXP = Path(__file__).resolve().parents[4]
OUT = EXP / "r12"
RUNS = OUT / "runs"
CLEAN_V11 = EXP / "r11/data/clean_natural_v11"
R11_E_CKPTS = EXP / "r11/runs/R11-E/checkpoints"

_paths = [
    str(p)
    for p in (
        EXP / "YuE/src",
        HERE,
        HERE.parent / "r11",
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

from r11_common import (  # noqa: E402,F401
    BUCKETS,
    LOCKABLE_METERS,
    PROMPTS,
    SEED,
    Progress,
    SUNG,
    abc_bpm,
    abc_meter,
    aesthetic_bo_score_v11,
    append,
    bar_density,
    bpm_1x_err_pct,
    bpm_1x_matches,
    bpm_matches,
    collapsed_lyric_sung_sections,
    est_syllables_multi,
    excess_sung_sections,
    format_closing_cue,
    format_section_cue,
    has_consec_interlude,
    has_midsong_intro,
    interlude_count,
    is_lyric_feasible,
    last_bar_has_vocal,
    max_consec_repeat_blocks,
    meter_matches,
    missing_sung_sections,
    note_syl_ratio,
    outro_stats,
    parse_prompt_bpm,
    parse_prompt_meter,
    product_metrics,
    quantize_left_s,
    read,
    rows,
    save,
    save_text,
    sec_after_outro,
    section_list,
    t4_frame_limits_v11,
    utc,
    vocal_notes_in_line,
    with_independent_seeds,
    write_rows,
)

# Unified R12 cue regexes: inline `% [left=XXs] <section>` and standalone `% [end=XXs]` (plus legacy `[left=XXs]`).
R12_INLINE_RE = re.compile(r"^% \[left=\d+s\] +", re.M)
R12_STANDALONE_RE = re.compile(r"^% \[(?:left|end)=\d+s\][ \t]*(?:\r?\n|$)", re.M)
R12_TERMINAL_RE = re.compile(r"^% \[(?:left|end)=\d+s\][ \t]*(?:\r?\n)?\Z", re.M)
R12_ANY_CUE_RE = re.compile(r"% \[(?:budget: |left=|end=)\d+[qs]\]")

_CREDIT_LOOP_RE = re.compile(
    r"(?:(?:作[词曲]|编曲|混音|制作人|演唱|词曲)(?:\s*[:：]?\s*[\u4e00-\u9fffA-Za-z]{1,4})?(?:\s+|$)){2,}"
)
_UNIT_LOOP_RE = re.compile(r"(.{1,6}?)\1{5,}")


def format_closing_cue_r12(rem_s: float) -> str:
    """Unambiguous standalone closing cue using `[end=XXs]` prefix (distinct from `% [left=XXs] <sec>`)."""
    return f"% [end={quantize_left_s(rem_s)}s]\n"


def strip_r12_text_only(text: str) -> str:
    return R12_INLINE_RE.sub("% ", R12_STANDALONE_RE.sub("", text or ""))


def strip_r12_annotations(text: str) -> str:
    """Remove R12/R11 cues while verifying native ABC music identity is untouched."""
    import duration_planner as dp

    clean = strip_r12_text_only(text)
    after = dp.parse_abc(clean)
    if clean != (text or ""):
        before = dp.parse_abc(strip_r12_text_only(R12_TERMINAL_RE.sub("", text)))
        if (before.voices, before.unit, before.bpm) != (after.voices, after.unit, after.bpm):
            raise dp.AbcError("R12 cue removal changed native music")
    return clean


def clean_hallucinations_anti_loop(text: str) -> str:
    """Strip common Whisper hallucination loops without touching genuine lyric phrases."""
    import r5_eval_run as ev

    s = _CREDIT_LOOP_RE.sub(" ", text or "")
    s = ev.clean_hallucinations(s)
    s = _UNIT_LOOP_RE.sub(r"\1\1", s)
    return re.sub(r"\s{2,}", " ", s).strip()


_CHORD_QUOTES_R12 = re.compile(r'"[^"]*"')
_PITCH_R12 = re.compile(r"[A-Ga-g]")


def vocal_motif_loops(abc: str | None) -> tuple[int, int]:
    """Chord-stripped consecutive vocal melody repeat runs: `(max_1bar_run, max_2bar_run)`.

    Catches robotic melodies that transpose only chord names (e.g. `"C"c4d4e4g4|"Am"c4d4e4g4`).
    """
    vlines = re.findall(r"^V: Vocal\n(?:(?:M|K):[^\n]+\n)*([^\n]+)", abc or "", re.M)
    mbars: list[str] = []
    for line in vlines:
        for raw in line.rstrip("|").split("|"):
            bar = raw.strip()
            if not bar or re.fullmatch(r"Z\d*", bar):
                continue
            stripped = _CHORD_QUOTES_R12.sub("", bar)
            if not _PITCH_R12.search(stripped):
                continue
            norm = re.sub(r"\s+", "", stripped)
            if norm:
                mbars.append(norm)
    if not mbars:
        return 0, 0
    max_1 = cur_1 = 1
    for i in range(1, len(mbars)):
        if mbars[i] == mbars[i - 1]:
            cur_1 += 1
            if cur_1 > max_1:
                max_1 = cur_1
        else:
            cur_1 = 1
    max_2 = 1 if len(mbars) >= 2 else 0
    for offset in (0, 1):
        pairs = [(mbars[j], mbars[j + 1]) for j in range(offset, len(mbars) - 1, 2)]
        cur_2 = 1 if pairs else 0
        for i in range(1, len(pairs)):
            if pairs[i] == pairs[i - 1]:
                cur_2 += 1
                if cur_2 > max_2:
                    max_2 = cur_2
            else:
                cur_2 = 1
    return max_1, max_2


def aesthetic_bo_score_r12(prompt: dict, row: dict, flex: bool = False) -> float:
    """R12 selector tightening surplus vocal notes and chord-stripped melody loops."""
    if flex:
        from r11_flex_eval import aesthetic_bo_score_flex
        base = float(aesthetic_bo_score_flex(prompt, row))
    else:
        base = float(aesthetic_bo_score_v11(prompt, row))
    if base >= 1e6:
        return base
    ratio = row.get("note_syl_ratio")
    ratio_v = float(ratio) if ratio is not None else 0.0
    m1 = row.get("vocal_motif_1bar_max")
    m2 = row.get("vocal_motif_2bar_max")
    if m1 is None or m2 is None:
        m1, m2 = vocal_motif_loops(row.get("stripped_abc") or "")
    m1, m2 = int(m1), int(m2)
    penalty = max(0.0, ratio_v - 1.35) * 20.0
    if m1 >= 3 or m2 >= 3 or (m2 >= 2 and ratio_v > 1.25):
        penalty += 14.0
    return float(base + penalty)


def transcribe_anti_loop(out: Path, panel: list[dict], renders: list[dict]) -> tuple[dict, dict]:
    """Run Whisper large-v3 with stricter anti-loop decoding alongside standard ev.transcribe()."""
    import r5_eval_run as ev

    files = {r["id"]: out / r["path"] for r in renders if r.get("rendered")}
    progress = Progress("lyric_eval_anti_loop", len(files), path=out / "progress.json")
    raw_al: dict = {}
    clean_al: dict = {}
    if files:
        import torch
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

        processor = AutoProcessor.from_pretrained(ev.MODEL)
        model = AutoModelForSpeechSeq2Seq.from_pretrained(
            ev.MODEL, dtype=torch.float16, low_cpu_mem_usage=True
        ).to("cuda").eval()
        generation = dict(
            task="transcribe",
            return_timestamps=True,
            condition_on_prev_tokens=False,
            compression_ratio_threshold=1.8,
            logprob_threshold=-0.8,
            no_speech_threshold=0.6,
            temperature=(0.0, 0.2, 0.4, 0.6, 0.8),
            max_new_tokens=384,
        )
        with ThreadPoolExecutor(3) as decode:
            for language, lang in (("Mandarin", "zh"), ("English", "en")):
                prompts = [p for p in panel if p["id"] in files and p["language"] == language]
                waves = decode.map(ev.load, [files[p["id"]] for p in prompts])
                for p, w in zip(prompts, waves, strict=True):
                    i = p["id"]
                    progress.update(operation="transcribe_anti_loop", item=i)
                    inp = processor(
                        w["array"],
                        sampling_rate=16000,
                        return_tensors="pt",
                        return_attention_mask=True,
                        truncation=False,
                        padding="longest",
                    )
                    extra = {"language": lang}
                    if lang == "zh":
                        extra["prompt_ids"] = processor.get_prompt_ids(
                            "以下是普通话的句子。", return_tensors="pt"
                        ).to("cuda")
                    with torch.inference_mode():
                        pred = model.generate(
                            inp.input_features.to("cuda", dtype=torch.float16),
                            attention_mask=inp.attention_mask.to("cuda"),
                            **generation,
                            **extra,
                        )
                    text = processor.batch_decode(pred, skip_special_tokens=True)[0]
                    raw_al[i] = ev.lyric_score(p, text, lang)
                    cleaned = clean_hallucinations_anti_loop(text)
                    clean_al[i] = raw_al[i] if cleaned == text else ev.lyric_score(p, cleaned, lang)
                    save(out / "lyric_anti_loop_partial.json", dict(raw=raw_al, clean=clean_al))
                    progress.update(len(raw_al))
        if raw_al.keys() != files.keys():
            raise ValueError(f"unscored audio languages (anti_loop) for {files.keys() - raw_al.keys()}")
    progress.update(operation="anti_loop ASR complete")
    save(
        out / "lyric_eval_anti_loop.json",
        dict(
            model=ev.MODEL,
            decoder="whisper-large-v3-anti-loop",
            utc=utc(),
            raw=raw_al,
            clean=clean_al,
        ),
    )
    return raw_al, clean_al


sys.path[:] = list(dict.fromkeys(_paths + sys.path))
