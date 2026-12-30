"""Production Guard-v9 / v9-Flex / Guard-v12 duration control and bundled LoRA support for YuE2.

Supports:
- Zero-training `base_guard_v9_flex` (±5%, cap 10s, default `num_candidates=4` Bo4 or `1` N=1)
- Zero-training `base_guard_v9` (strict, default `num_candidates=4` Bo4 or `1` N=1)
- Clocked R12 `r12_guard_v12_flex` / `r12_guard_v12` (`% [left=XXs]` + `% [end=XXs]`, strict `N=1` default;
  bundled `r12d` = `L8–27 full β=0.30` default, or `--adapter r12c` = `L12–27 attn-only`)
- Legacy `lora_guard_v9` (`R10-C` Top-16 Attn LoRA + conditional Bo2) and `*_guard_v8` aliases.

All heavy runtime dependencies (`torch`, `safetensors`, `huggingface_hub`, `numpy`) are imported lazily
so pure-Python ABC parsing, guard state checks, scoring, and unit tests work without a GPU.
"""
from __future__ import annotations

from collections import Counter
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field, replace
from fractions import Fraction
import json
import math
from pathlib import Path
import re
import time
import unicodedata

from .protocol import (
    ABC_END,
    ABC_START,
    CODEC_OFFSET,
    CONTEXT,
    EOD,
    INSTRUCTIONS,
    MUSIC_END,
    GenerationConfig,
    SongRequest,
    resolve_sampling,
    token_prefixes,
)

# ---------------------------------------------------------------------------
# Constants & defaults
# ---------------------------------------------------------------------------

SUNG_SECTIONS = frozenset(("verse", "chorus", "pre-chorus", "bridge"))
LOCKABLE_METERS = frozenset(("4/4", "3/4", "6/8", "2/4", "5/4", "12/8"))
VALID_MODES = (
    "base_guard_v9",
    "base_guard_v9_flex",
    "lora_guard_v9",
    "r12_guard_v12",
    "r12_guard_v12_flex",
    "nat_clean",
)
_MODE_ALIASES = {
    "base_guard_v8": "base_guard_v9",
    "lora_guard_v8": "lora_guard_v9",
    "prompt_guard_v8": "lora_guard_v9",
    "prompt_guard_v9": "lora_guard_v9",
}

DEFAULT_R10C_ADAPTER_REL = Path(
    "experiments/duration_control/checkpoints/r10c_top16_attn_ep1"
)
DEFAULT_R12C_ADAPTER_REL = Path(
    "experiments/duration_control/checkpoints/r12c_top16_attn_ep2"
)
DEFAULT_R12D_ADAPTER_REL = Path(
    "experiments/duration_control/checkpoints/r12d_l8_full_kl030_ep5"
)

_VOICES = ("Vocal", "Ins")
_DURATIONS = frozenset((1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48))
_QUALITIES = (
    "", "m", "dim", "aug", "7", "maj7", "m7", "dim7", "m7b5",
    "sus4", "sus2", "6", "m6", "7sus4", "m(maj7)",
)
_PITCH_NAME = r"[A-G](?:bb|##|b|#)?"
_CHORD_RE = re.compile(
    _PITCH_NAME + "(?:" + "|".join(re.escape(q) for q in _QUALITIES)
    + ")(?:/" + _PITCH_NAME + ")?"
)
_TOKEN_RE = re.compile(
    r'"(?P<chord>[^"\n]*)"|\[K:(?P<key>[^\]\n]+)\]|'
    r"(?P<acc>\^\^|__|\^|_|=)?(?P<note>[A-Ga-gz])"
    r"(?P<oct>[,']*)(?P<duration>[0-9]*)(?P<tie>-?)"
)
_NATURAL = dict(zip("CDEFGAB", (0, 2, 4, 5, 7, 9, 11)))
_KEYS = {
    **dict(zip(("Cb", "Gb", "Db", "Ab", "Eb", "Bb", "F", "C", "G", "D", "A", "E", "B", "F#", "C#"), range(-7, 8))),
    **dict(zip(("Abm", "Ebm", "Bbm", "Fm", "Cm", "Gm", "Dm", "Am", "Em", "Bm", "F#m", "C#m", "G#m", "D#m", "A#m"), range(-7, 8))),
}

_PROMPT_BPM_RE = re.compile(r"\b(\d{2,3})\s*BPM\b", re.I)
_PROMPT_METER_RE = re.compile(r"\b(2/4|3/4|4/4|5/4|6/8|7/8|12/8)\b")
_ABC_BPM_RE = re.compile(r"^Q:1/4=(\d+)", re.M)
_ABC_METER_RE = re.compile(r"^M:([^\n]+)", re.M)
_SEC_HDR_RE = re.compile(r"^%(?:\s+\[left=\d+[qs]\])?\s+([A-Za-z-]+)\b", re.M)
_SECTION_LINE_RE = re.compile(r"^%(?:\s+\[left=\d+[qs]\])?\s+([A-Za-z-]+)\b")
_LYR_HDR_RE = re.compile(r"\[\s*([a-zA-Z-]+)\s*\]")
_OUTRO_LINE_RE = re.compile(r"^%(?:\s+\[left=\d+[qs]\])?\s+outros?\b", re.I | re.M)
_SILENCE_LINE_RE = re.compile(r"^% +silence(?:d)?\b", re.I | re.M)
_CHORD_QUOTES_RE = re.compile(r'"[^"]*"')
_PITCH_RE = re.compile(r"[A-Ga-g]")
_NOTE_OR_TIE_RE = re.compile(r"[A-Ga-g][',]*\d*(-)?")
_LATIN_WORD_RE = re.compile(r"[a-z]+")
_VOCAL_EVENTS_RE = re.compile(
    r"^%(?:\s+\[left=\d+[qs]\])?\s+([A-Za-z-]+)\b|^V: Vocal\n(?:(?:M|K):[^\n]+\n)*([^\n]+)",
    re.M,
)

# Clock-comment stripping patterns (legacy R2/R4/R5 + R11/R12 seconds cues)
_LEGACY_STANDALONE_RE = re.compile(r"^% \[(?:budget: |left=|:?\s*left: )\d+q\][ \t]*(?:\r?\n|$)", re.M)
_LEGACY_INLINE_RE = re.compile(r"^% \[left=\d+q\] +", re.M)
_LEGACY_R2_LEFT_RE = re.compile(r"^% \[left: \d+q\][ \t]*(?:\r?\n|$)", re.M)
_R12_INLINE_RE = re.compile(r"^% \[left=\d+s\] +", re.M)
_R12_STANDALONE_RE = re.compile(r"^% \[(?:left|end)=\d+s\][ \t]*(?:\r?\n|$)", re.M)
_ANY_CUE_RE = re.compile(r"% \[(?:budget: |left=|end=)\d+[qs]\]")
_LORA_KEY_RE = re.compile(r"^(?:base_model\.model\.)?(.+)\.lora_(A|B)\.weight$")

_SILENCE_TOKEN_IDS = (21162, 68088, 91681)
_OUTRO_TOKEN_IDS = (60658, 4371, 56873)


def _bundled_adapter(rel_path: Path, label: str) -> Path:
    path = Path(__file__).resolve().parents[2] / rel_path
    if not (path / "adapter_model.safetensors").is_file() or not (path / "adapter_config.json").is_file():
        raise FileNotFoundError(
            f"Bundled {label} checkpoint not found at {path}. "
            "Pass adapter_path=... explicitly or use mode='base_guard_v9_flex'."
        )
    return path


def default_r10c_adapter() -> Path:
    """Return the path to the bundled sanitized R10-C LoRA checkpoint."""
    return _bundled_adapter(DEFAULT_R10C_ADAPTER_REL, "R10-C")


def default_r12c_adapter() -> Path:
    """Return the path to the bundled sanitized R12-C (L12-27 Attn-only) LoRA checkpoint."""
    return _bundled_adapter(DEFAULT_R12C_ADAPTER_REL, "R12-C")


def default_r12d_adapter() -> Path:
    """Return the path to the bundled sanitized R12-D (L8-27 full, beta=0.30) LoRA checkpoint."""
    return _bundled_adapter(DEFAULT_R12D_ADAPTER_REL, "R12-D")


def quantize_left_s(rem_s: float) -> int:
    """Quantize remaining seconds: 5s grid above 20s, 1s grid at/below 20s."""
    r = max(0.0, float(rem_s))
    return int(round(r / 5.0) * 5) if r > 20.0 else int(round(r))


def format_section_cue(rem_s: float) -> str:
    return f" [left={quantize_left_s(rem_s)}s]"


def format_closing_cue_r12(rem_s: float) -> str:
    return f"% [end={quantize_left_s(rem_s)}s]\n"


def flex_tol_s(target_s: float) -> float:
    """Flexible duration tolerance: ±5% of target capped at 10s."""
    return min(10.0, 0.05 * float(target_s))


def _normalize_mode(mode: str) -> str:
    mode = _MODE_ALIASES.get(mode, mode)
    if mode not in VALID_MODES:
        raise ValueError(f"mode must be one of {VALID_MODES}, got {mode!r}")
    return mode


# ---------------------------------------------------------------------------
# Self-contained native two-voice ABC parser & audit helpers
# ---------------------------------------------------------------------------


class AbcError(ValueError):
    """Unsupported ABC notation or structural invariant violation."""


def _fail(condition: bool, message: str) -> None:
    if condition:
        raise AbcError(message)


def key_accidentals(key: str) -> dict[str, int]:
    _fail(key not in _KEYS, f"Unsupported key {key!r}; use a standard major or minor K: field")
    count = _KEYS[key]
    result = {letter: 0 for letter in _NATURAL}
    for letter in ("FCGDAEB" if count > 0 else "BEADGCF")[:abs(count)]:
        result[letter] = 1 if count > 0 else -1
    return result


def meter_value(text: str) -> tuple[int, int]:
    match = re.fullmatch(r"([1-9][0-9]*)/([1-9][0-9]*)", text)
    _fail(match is None, f"Unsupported meter {text!r}; write an explicit fraction")
    n, d = map(int, match.groups())
    _fail(d > 1024 or d & (d - 1) != 0, f"Unsupported meter denominator {d}")
    return n, d


@dataclass
class Voice:
    meter: tuple[int, int]
    key: str
    time: Fraction = Fraction(0)
    notes: list = field(default_factory=list)
    bars: list = field(default_factory=list)
    chords: list = field(default_factory=list)
    keys: list = field(default_factory=list)
    pending: tuple | None = None


@dataclass
class Score:
    text: str
    unit: Fraction
    bpm: int
    voices: dict[str, Voice]
    music_lines: dict[int, str]


def _parse_bar(body: str, voice: Voice, unit: Fraction, context: str) -> None:
    n, d = voice.meter
    length = Fraction(4 * n, d)
    start = voice.time
    offset = Fraction(0)
    local: dict[str, int] = {}
    if body == "Z":
        _fail(voice.pending is not None, f"{context}: tie enters a full-measure rest")
        offset = length
    else:
        cursor = 0
        while cursor < len(body):
            if body[cursor].isspace():
                cursor += 1
                continue
            match = _TOKEN_RE.match(body, cursor)
            _fail(match is None, f"{context}: unsupported token at {body[cursor:cursor + 24]!r}")
            cursor = match.end()
            chord, key = match.group("chord", "key")
            _fail(offset >= length, f"{context}: event after the measure end")
            if chord is not None:
                _fail(_CHORD_RE.fullmatch(chord) is None, f"{context}: unsupported chord {chord!r}")
                voice.chords.append((start + offset, chord))
                continue
            if key is not None:
                key_accidentals(key)
                voice.key = key
                voice.keys.append((start + offset, key))
                local = {}
                continue
            note, acc, octave, tie = match.group("note", "acc", "oct", "tie")
            units = int(match.group("duration") or "1")
            _fail(units not in _DURATIONS, f"{context}: unsupported duration {units}")
            duration = units * unit * 4
            _fail(offset + duration > length, f"{context}: note/rest exceeds meter duration")
            _fail("," in octave and "'" in octave, f"{context}: mixed octave marks")
            if note == "z":
                _fail(bool(acc or octave or tie), f"{context}: rest cannot have accidentals, octaves, or ties")
                _fail(voice.pending is not None, f"{context}: tie enters a rest")
            else:
                letter = note.upper()
                written = 60 + _NATURAL[letter] + (12 if note.islower() else 0)
                written += 12 * (octave.count("'") - octave.count(","))
                alteration = local.get(letter, key_accidentals(voice.key)[letter])
                if acc:
                    alteration = {"=": 0, "_": -1, "__": -2, "^": 1, "^^": 2}[acc]
                    local[letter] = alteration
                pitch = written + alteration
                if voice.pending is not None:
                    old_pitch, old_written = voice.pending
                    if not acc and written == old_written:
                        pitch = old_pitch
                    _fail(pitch != old_pitch, f"{context}: tie changes pitch from {old_pitch} to {pitch}")
                    voice.notes[-1][2] += duration
                else:
                    _fail(not 0 <= pitch <= 127, f"{context}: pitch {pitch} is outside MIDI range")
                    voice.notes.append([start + offset, pitch, duration])
                voice.pending = (pitch, written) if tie else None
            offset += duration
    _fail(offset != length, f"{context}: duration {offset} quarter notes != meter duration {length}")
    voice.bars.append((start, length, voice.meter))
    voice.time += length


def parse_abc(text: str) -> Score:
    """Validate and parse the native YuE2 two-voice ABC dialect."""
    lines = text.splitlines()
    _fail(len(lines) < 12, "Incomplete native two-voice ABC")
    _fail(lines[0:2] != ["X:1", "T:"], "Expected native X:1 and blank T: header")
    _fail(not lines[2].startswith("M:"), "Missing header M:")
    meter = meter_value(lines[2][2:])
    unit_match = re.fullmatch(r"L:1/([1-9][0-9]*)", lines[3])
    _fail(unit_match is None, "Expected L:1/<power of two>, usually L:1/32")
    denominator = int(unit_match.group(1))
    _fail(denominator > 1024 or denominator & (denominator - 1) != 0, "Unsupported L: denominator")
    unit = Fraction(1, denominator)
    tempo_match = re.fullmatch(r"Q:1/4=([1-9][0-9]*)", lines[4])
    _fail(tempo_match is None, "Expected integer quarter-note tempo Q:1/4=<BPM>")
    expected_voices = [
        'V: Vocal clef=treble name="Vocal Melody" snm="Vocal"',
        'V: Ins clef=treble name="Ins Melody" snm="Inst."',
    ]
    _fail(lines[5:7] != expected_voices, "Preserve native Vocal and Ins voice definitions")
    _fail(not lines[7].startswith("K:"), "Missing header K:")
    key = lines[7][2:]
    key_accidentals(key)
    voices = {name: Voice(meter, key, keys=[(Fraction(0), key)]) for name in _VOICES}
    music_lines: dict[int, str] = {}
    cursor = 8
    group = 0
    while cursor < len(lines):
        while cursor < len(lines) and lines[cursor].startswith("% "):
            cursor += 1
        _fail(cursor == len(lines), "Dangling section comment without music")
        group += 1
        counts = []
        for name in _VOICES:
            context = f"group {group}, {name}"
            _fail(cursor >= len(lines) or lines[cursor] != f"V: {name}", f"{context}: expected V: {name}")
            cursor += 1
            voice = voices[name]
            fields: set[str] = set()
            while cursor < len(lines) and lines[cursor].startswith(("M:", "K:")):
                field_name, value = lines[cursor].split(":", 1)
                _fail(field_name in fields, f"{context}: duplicate {field_name}: field")
                fields.add(field_name)
                if field_name == "M":
                    voice.meter = meter_value(value)
                else:
                    key_accidentals(value)
                    voice.key = value
                    voice.keys.append((voice.time, value))
                cursor += 1
            _fail(cursor >= len(lines), f"{context}: missing music line")
            line = lines[cursor]
            _fail(not line.endswith("|"), f"{context}: music line must end with a plain barline")
            music_lines[cursor] = name
            cursor += 1
            bars = []
            for bar in line[:-1].split("|"):
                bar = bar.strip()
                _fail(not bar, f"{context}: empty measure or unsupported double/repeat barline")
                rest = re.fullmatch(r"Z([2-4])?", bar)
                if rest:
                    bars.extend(["Z"] * int(rest.group(1) or "1"))
                else:
                    bars.append(bar)
            _fail(not 1 <= len(bars) <= 4, f"{context}: expected 1-4 measures after expanding Z rests")
            counts.append(len(bars))
            for bar in bars:
                _parse_bar(bar, voice, unit, f"{context}, bar {len(voice.bars) + 1}")
        _fail(counts[0] != counts[1], f"group {group}: voices have different measure counts")
    for name, voice in voices.items():
        _fail(voice.pending is not None, f"{name}: unresolved tie at end of score")
    _fail(voices["Ins"].chords != [], "Native chord symbols belong in Vocal, not Ins")
    _fail(voices["Vocal"].bars != voices["Ins"].bars, "Voice meter/time grids differ")
    _fail(voices["Vocal"].keys != voices["Ins"].keys, "Voice key-change timelines differ")
    return Score(text, unit, int(tempo_match.group(1)), voices, music_lines)


def count_bars(line: str) -> int:
    if not line.endswith("|"):
        raise AbcError("Music line lacks a final barline")
    count = 0
    for body in line[:-1].split("|"):
        body = body.strip()
        if not body:
            raise AbcError("Empty measure")
        rest = re.fullmatch(r"Z([2-4])", body)
        count += int(rest.group(1)) if rest else 1
    if not 1 <= count <= 4:
        raise AbcError(f"Unexpected expanded group size {count}")
    return count


def strip_clock_annotations(abc_text: str) -> str:
    text = _LEGACY_R2_LEFT_RE.sub("", abc_text)
    text = _LEGACY_STANDALONE_RE.sub("", text)
    text = _LEGACY_INLINE_RE.sub("% ", text)
    text = _R12_STANDALONE_RE.sub("", text)
    return _R12_INLINE_RE.sub("% ", text)


def _rest_bars(voice: Voice) -> set[int]:
    silent: set[int] = set()
    i = 0
    for bar, (start, length, _) in enumerate(voice.bars):
        while i < len(voice.notes) and voice.notes[i][0] + voice.notes[i][2] <= start:
            i += 1
        if i == len(voice.notes) or voice.notes[i][0] >= start + length:
            silent.add(bar)
    return silent


def parse_prompt_bpm(style: str | None) -> int | None:
    match = _PROMPT_BPM_RE.search(style or "")
    return int(match.group(1)) if match else None


def parse_prompt_meter(style: str | None) -> str | None:
    match = _PROMPT_METER_RE.search(style or "")
    return match.group(1) if match else None


def abc_bpm(abc: str | None) -> int | None:
    match = _ABC_BPM_RE.search(abc or "")
    return int(match.group(1)) if match else None


def abc_meter(abc: str | None) -> str | None:
    match = _ABC_METER_RE.search(abc or "")
    return match.group(1).strip() if match else None


def meter_matches(style: str | None, abc: str | None) -> bool:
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


def bpm_1x_matches(style: str | None, abc: str | None, tol: float = 0.14) -> bool:
    req = parse_prompt_bpm(style)
    if not req:
        return True
    got = abc_bpm(abc)
    if not got:
        return False
    return abs(got - req) / req <= tol


def bpm_matches(style: str | None, abc: str | None, tol: float = 0.14) -> bool:
    req = parse_prompt_bpm(style)
    if not req:
        return True
    got = abc_bpm(abc)
    if not got:
        return False
    return any(abs(got - target) / target <= tol for target in (req, req * 2.0, req * 0.5))


def section_list(abc: str | None) -> list[str]:
    return [s.lower().replace("prechorus", "pre-chorus") for s in _SEC_HDR_RE.findall(abc or "")]


def has_midsong_intro(abc: str | None) -> bool:
    secs = section_list(abc)
    return any(s == "intro" for s in secs[1:])


def has_consec_interlude(abc: str | None) -> bool:
    secs = section_list(abc)
    return any(
        secs[i] in ("interlude", "instrumental") and secs[i + 1] in ("interlude", "instrumental")
        for i in range(len(secs) - 1)
    )


def missing_sung_sections(lyrics: str | None, abc: str | None) -> bool:
    req = {
        s.lower().replace("prechorus", "pre-chorus")
        for s in _LYR_HDR_RE.findall(lyrics or "")
    } & SUNG_SECTIONS
    got = set(section_list(abc)) & SUNG_SECTIONS
    return bool(req - got)


def vocal_notes_in_line(line: str, prev_tied: bool = False) -> tuple[int, bool]:
    """Count distinct pitched vocal noteheads in one ABC music line, preserving ties."""
    clean = _CHORD_QUOTES_RE.sub("", line or "")
    added = 0
    for m in _NOTE_OR_TIE_RE.finditer(clean):
        if not prev_tied:
            added += 1
        prev_tied = bool(m.group(1))
    return added, prev_tied


def vocal_note_count(abc: str | None) -> int:
    count = 0
    prev_tied = False
    for line in re.findall(r"^V: Vocal\n(?:(?:M|K):[^\n]+\n)*([^\n]+)", abc or "", re.M):
        added, prev_tied = vocal_notes_in_line(line, prev_tied)
        count += added
    return count


def est_syllables_multi(lyrics: str | None) -> int:
    """Multilingual syllable estimate: CJK/Kana/Hangul = 1, Latin words = 1.35."""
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
    latin = _LATIN_WORD_RE.findall(re.sub("['\u2019]", "", s))
    return max(1, cjk + round(1.35 * len(latin)))


def note_syl_ratio(lyrics: str | None, abc: str | None) -> float:
    return vocal_note_count(abc) / est_syllables_multi(lyrics)


def bar_density(abc: str | None) -> tuple[int, int, float]:
    bars = sung = 0
    for line in re.findall(r"^V: Vocal\n(?:(?:M|K):[^\n]+\n)*([^\n]+)", abc or "", re.M):
        for raw in line.rstrip("|").split("|"):
            bar = raw.strip()
            if not bar:
                continue
            rest = re.fullmatch(r"Z(\d+)", bar)
            bars += int(rest.group(1)) if rest else 1
            if not rest and _PITCH_RE.search(_CHORD_QUOTES_RE.sub("", bar)):
                sung += 1
    return bars, sung, sung / bars if bars else 0.0


def vocal_quality(stripped_abc: str | None) -> dict:
    bars: list[str] = []
    sung = False
    run = longest = 0
    for event in _VOCAL_EVENTS_RE.finditer(stripped_abc or ""):
        section, line = event.groups()
        if section:
            sung = section.casefold().replace("prechorus", "pre-chorus") in SUNG_SECTIONS
            run = 0
            continue
        for raw in line.rstrip("|").split("|"):
            bar = raw.strip()
            count = int(bar[1]) if re.fullmatch(r"Z[2-4]", bar) else 1
            if count > 1:
                bars.extend(["Z"] * count)
            else:
                bars.append(bar)
            if sung and not _PITCH_RE.search(_CHORD_QUOTES_RE.sub("", bar)):
                run += count
                longest = max(longest, run)
            else:
                run = 0
    return {
        "motif_repetition": (len(bars) - len(set(bars))) / len(bars) if bars else None,
        "max_consec_sung_rest": longest,
    }


def polish_bpm(abc_text: str, target_s: float) -> tuple[str, int, float, bool]:
    """Adjust initial integer quarter tempo within +/-5% to minimize duration error."""
    score = parse_abc(abc_text)
    original = score.bpm
    seconds = float(score.voices["Ins"].time * 60 / original)
    choices = range(math.ceil(95 * original / 100), 105 * original // 100 + 1)
    bpm = min(choices, key=lambda b: (abs(seconds * original / b - target_s), abs(b - original)))
    if bpm == original:
        return abc_text, original, seconds, False
    updated = re.sub(r"^Q:1/4=\d+", f"Q:1/4={bpm}", abc_text, count=1, flags=re.M)
    new_score = parse_abc(updated)
    return updated, new_score.bpm, float(new_score.voices["Ins"].time * 60 / new_score.bpm), True


def polish_bpm_flex(abc_text: str, target_s: float) -> tuple[str, int, float, bool]:
    """Deadband BPM polish: zero warp inside ±max(0.75, 0.65*tol_s); minimal ±5% shift otherwise."""
    score = parse_abc(abc_text)
    original = score.bpm
    seconds = float(score.voices["Ins"].time * 60 / original)
    tol_s = flex_tol_s(target_s)
    inner_s = max(0.75, 0.65 * tol_s)
    if abs(seconds - float(target_s)) <= inner_s:
        return abc_text, original, seconds, False
    goal_s = float(target_s) + inner_s if seconds > float(target_s) else float(target_s) - inner_s
    choices = range(math.ceil(95 * original / 100), 105 * original // 100 + 1)
    bpm = min(choices, key=lambda b: (abs(seconds * original / b - goal_s), abs(b - original)))
    if bpm == original:
        return abc_text, original, seconds, False
    updated = re.sub(r"^Q:1/4=\d+", f"Q:1/4={bpm}", abc_text, count=1, flags=re.M)
    new_score = parse_abc(updated)
    return updated, new_score.bpm, float(new_score.voices["Ins"].time * 60 / new_score.bpm), True


def describe_abc(abc_text: str, truncated: bool = False, **info) -> dict:
    clean = strip_clock_annotations(abc_text)
    row = {
        "raw_abc": abc_text,
        "stripped_abc": clean,
        "truncated": truncated,
        "abc_valid": False,
        **info,
    }
    row["silence"] = len(_SILENCE_LINE_RE.findall(clean))
    row["seen_outro"] = bool(_OUTRO_LINE_RE.search(clean))
    if row["seen_outro"] and not row.get("outro_source"):
        row["outro_source"] = "natural"
    if truncated:
        row["error"] = "token limit"
        return row
    if _ANY_CUE_RE.search(clean):
        row["error"] = "unstripped duration cue"
        return row
    try:
        score = parse_abc(clean)
    except (ValueError, OverflowError) as exc:
        row["error"] = str(exc)
        return row
    vocal, ins = score.voices["Vocal"], score.voices["Ins"]
    vr, ir = _rest_bars(vocal), _rest_bars(ins)
    n = len(vocal.bars)
    bars_total, sung_bars, sung_pct = bar_density(clean)
    vq = vocal_quality(clean)
    row.update(
        abc_valid=True,
        T_abc=float(vocal.time * 60 / score.bpm),
        bpm=score.bpm,
        bars=n,
        elapsed_q=float(vocal.time),
        meter=abc_meter(clean),
        rest_ratio=len(vr & ir) / n if n else 0.0,
        vocal_rest_ratio=len(vr) / n if n else 0.0,
        vocal_total_bars=bars_total,
        vocal_sung_bars=sung_bars,
        vocal_sung_pct=sung_pct,
        motif_repetition=vq["motif_repetition"],
        max_consec_sung_rest=vq["max_consec_sung_rest"],
    )
    return row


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
    return bool(_PITCH_RE.search(_CHORD_QUOTES_RE.sub("", last)))


def outro_stats(abc: str | None) -> dict:
    """Measure outro presence, bar count, vocal bar count, and post-outro restarts."""
    text = abc or ""
    secs = section_list(text)
    has_outro = "outro" in secs
    sao = has_outro and secs.index("outro") < len(secs) - 1
    if not has_outro:
        return {"has_outro": False, "outro_bars": 0, "outro_vocal_bars": 0, "sec_after_outro": False}
    parts = list(_SEC_HDR_RE.finditer(text))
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
                    if _PITCH_RE.search(_CHORD_QUOTES_RE.sub("", bar)):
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
    out: list[str] = []
    for s in _LYR_HDR_RE.findall(lyrics or ""):
        norm = s.lower().replace("prechorus", "pre-chorus")
        if norm in SUNG_SECTIONS:
            out.append(norm)
    return out


def collapsed_lyric_sung_sections(lyrics: str | None) -> list[str]:
    out: list[str] = []
    for s in raw_lyric_sung_sections(lyrics):
        if not out or out[-1] != s:
            out.append(s)
    return out


def excess_sung_sections(lyrics: str | None, abc: str | None) -> int:
    raw = raw_lyric_sung_sections(lyrics)
    col = collapsed_lyric_sung_sections(lyrics)
    abc_sung = [s for s in section_list(abc) if s in SUNG_SECTIONS]
    allowed = max(len(raw), len(col) + 1)
    return max(0, len(abc_sung) - allowed)


def needs_bo2_retry(row: dict) -> bool:
    """Return True when a single Guard-v9 draw should trigger one conditional retry."""
    if not row.get("abc_valid") or row.get("truncated"):
        return True
    if row.get("end_reason") != "sampled_abc_end":
        return True
    if row.get("sec_after_outro") or row.get("last_bar_has_vocal"):
        return True
    if float(row.get("motif_repetition") or 0.0) > 0.52:
        return True
    if int(row.get("interlude_count") or 0) >= 3 or int(row.get("max_consec_repeat_blocks") or 0) >= 2:
        return True
    if int(row.get("max_consec_sung_rest") or 0) > 4:
        return True
    if row.get("note_syl_ratio") is not None and float(row["note_syl_ratio"]) < 0.80:
        return True
    return False


def _is_natural_end(row: dict) -> bool:
    return row.get("end_reason") == "sampled_abc_end" and row.get("outro_source") != "injected"


def aesthetic_bo_score_v10(target_s: float, style: str, lyrics: str, row: dict) -> float:
    """Legacy Bo4 selector retained for backwards compatibility."""
    if not row.get("abc_valid") or row.get("truncated") or row.get("T_abc") is None:
        return 1e6
    abc = row.get("stripped_abc") or ""
    err_s = abs(float(row["T_abc"]) - float(target_s))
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
        - (1.5 if _is_natural_end(row) else 0.0)
    )


def aesthetic_bo_score_v11(target_s: float, style: str, lyrics: str, row: dict) -> float:
    """Structure-first Bo selector with two-tier duration-feasibility gate."""
    if not row.get("abc_valid") or row.get("truncated") or row.get("T_abc") is None:
        return 2e6
    abc = row.get("stripped_abc") or ""
    tgt = float(target_s)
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


def vocal_motif_loops(abc: str | None) -> tuple[int, int]:
    """Chord-stripped consecutive vocal melody repeat runs: `(max_1bar_run, max_2bar_run)`."""
    vlines = re.findall(r"^V: Vocal\n(?:(?:M|K):[^\n]+\n)*([^\n]+)", abc or "", re.M)
    mbars: list[str] = []
    for line in vlines:
        for raw in line.rstrip("|").split("|"):
            bar = raw.strip()
            if not bar or re.fullmatch(r"Z\d*", bar):
                continue
            stripped = _CHORD_QUOTES_RE.sub("", bar)
            if not _PITCH_RE.search(stripped):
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


def aesthetic_bo_score_flex(target_s: float, style: str, lyrics: str, row: dict) -> float:
    """Structure-first Bo selector with ±0.85*tol_s deadband and ±tol_s tier gate."""
    if not row.get("abc_valid") or row.get("truncated") or row.get("T_abc") is None:
        return 2e6
    abc = row.get("stripped_abc") or ""
    tgt = float(target_s)
    tol_s = flex_tol_s(tgt)
    err_s = abs(float(row["T_abc"]) - tgt)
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
        0.05 * err_s
        + 2.5 * max(0.0, err_s - 0.85 * tol_s)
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


def aesthetic_bo_score_v12(
    target_s: float,
    style: str,
    lyrics: str,
    row: dict,
    *,
    flex: bool = False,
) -> float:
    """R12 selector adding surplus vocal-note and chord-stripped melody-loop penalties."""
    base = (
        aesthetic_bo_score_flex(target_s, style, lyrics, row)
        if flex
        else aesthetic_bo_score_v11(target_s, style, lyrics, row)
    )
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


# ---------------------------------------------------------------------------
# Guard-v8/v9/v12 vocabulary & streaming state machines
# ---------------------------------------------------------------------------

_VOCAB_CACHE: dict[object, dict[str, tuple[int, ...]]] = {}


def build_guard_vocab(tokenizer) -> dict[str, tuple[int, ...]]:
    """Build and cache token ID groups used by GuardV9 logits masks."""
    cache_key = getattr(tokenizer, "merge_file", None) or id(tokenizer)
    cached = _VOCAB_CACHE.get(cache_key)
    if cached is not None:
        return cached

    n_vocab = tokenizer._enc.n_vocab if hasattr(tokenizer, "_enc") else tokenizer.vocab_size
    starts: dict[str, set[int]] = {
        s: set()
        for s in (*SUNG_SECTIONS, "meter", "key_change", "silence", "outro", "intro", "interlude", "tie", "percent_all", "percent_cross")
    }
    names = {k: ("pre" if k == "pre-chorus" else k) for k in SUNG_SECTIONS | {"silence", "outro"}}
    for i in range(n_vocab):
        piece = tokenizer.decode([i])
        if piece.startswith("%"):
            starts["percent_all"].add(i)
            if len(piece) > 1:
                starts["percent_cross"].add(i)
        stripped_ws = piece.lstrip(" \t")
        if stripped_ws.startswith("M"):
            starts["meter"].add(i)
        if stripped_ws.startswith("K"):
            starts["key_change"].add(i)
        if "-" in piece:
            starts["tie"].add(i)
        lower = piece.lstrip(" ").casefold()
        for name, prefix in names.items():
            if lower.startswith(prefix):
                starts[name].add(i)
        if lower.startswith("intro"):
            starts["intro"].add(i)
        if lower.startswith(("inter", "inst")):
            starts["interlude"].add(i)

    # Include split spellings such as " Out" + "ro", never banning bare spaces.
    for name, prefix in names.items():
        for word in (prefix, prefix.title(), prefix.upper(), name, name.title(), name.upper()):
            for space in ("", " "):
                encoded = tokenizer.encode(space + word)
                if encoded:
                    tok_id = encoded[0]
                    if tokenizer.decode([tok_id]).strip():
                        starts[name].add(tok_id)
    for word in ("intro", "Intro", "INTRO"):
        for space in ("", " "):
            encoded = tokenizer.encode(space + word)
            if encoded:
                tok_id = encoded[0]
                piece = tokenizer.decode([tok_id]).lstrip(" ").casefold()
                if piece and not "interlude".startswith(piece) and not "instrumental".startswith(piece):
                    starts["intro"].add(tok_id)
    for word in ("interlude", "Interlude", "INTERLUDE", "instrumental", "Instrumental", "INSTRUMENTAL"):
        for space in ("", " "):
            encoded = tokenizer.encode(space + word)
            if encoded:
                tok_id = encoded[0]
                piece = tokenizer.decode([tok_id]).lstrip(" ").casefold()
                if piece and not "intro".startswith(piece):
                    starts["interlude"].add(tok_id)

    vocab = {k: tuple(sorted(v)) for k, v in starts.items()}
    _VOCAB_CACHE[cache_key] = vocab
    return vocab


def _partial_bars(partial: str) -> int:
    total = 0
    for raw in partial.split("|")[:-1]:
        bar = raw.strip()
        if not bar:
            continue
        m = re.fullmatch(r"Z(\d*)", bar)
        total += int(m.group(1) or 1) if m else 1
    return total


def _count_bar_rests(line: str, consec: int) -> int:
    for raw in line.rstrip("|").split("|"):
        bar = raw.strip()
        if not bar:
            continue
        m = re.fullmatch(r"Z([2-9]\d*)", bar)
        if m:
            consec += int(m.group(1))
        elif _PITCH_RE.search(_CHORD_QUOTES_RE.sub("", bar)):
            consec = 0
        else:
            consec += 1
    return consec


class GuardV9:
    """Streaming unclocked Guard-v9 state machine for YuE2 two-voice ABC planning.

    Key protections:
    1. Header `M:` meter lock right after `X:1\\nT:\\n` when style specifies a standard meter.
    2. Always bans mid-song `K:` key changes (persisting in the final 128-token tail) and mid-song `M:` changes in duration-control modes.
    3. Terminal `% outro` lock persisting even inside the final 128-token tail (zero post-outro restarts).
    4. Wide soft-landing window + atomic guaranteed outro entry (no jump-window skip) + clean paired barline EOS guard.
    5. Lyric-pressure dynamic intro/interlude gating, anti-ping-pong max interludes (<=2), monotonic lyric cursor, and repeat-block breaker.
    6. Delayed `force_end()` safety floor so natural sampled endings win before any guillotine cut.
    """

    def __init__(
        self,
        target_s: float,
        mode: str = "base_guard_v9",
        lyrics: str = "",
        style: str = "",
        use_section_guard: bool = True,
    ):
        self.mode = _normalize_mode(mode)
        self.duration_control = self.mode != "nat_clean"
        self.guarded = True
        self.anti_pad = self.duration_control
        self.target_s = float(target_s)

        headers = {
            s.lower().replace("prechorus", "pre-chorus")
            for s in _LYR_HDR_RE.findall(lyrics or "")
        }
        self.lyric_headers = headers
        keep_chorus = {"chorus"} if (headers & SUNG_SECTIONS) == {"verse"} else set()
        self.forbidden = (
            tuple(sorted((SUNG_SECTIONS - headers) - keep_chorus))
            if (use_section_guard and headers and self.duration_control)
            else ()
        )
        self.lyric_order = collapsed_lyric_sung_sections(lyrics or "")
        self.sung_cursor = 0
        self.visited_sung_count = 0

        req_meter = parse_prompt_meter(style)
        self.target_meter = req_meter if req_meter in LOCKABLE_METERS else None
        self._injected_meter = False
        self.meter_locked = False

        self.target_syllables = est_syllables_multi(lyrics or "")
        self.emitted_vocal_notes = 0
        self._vocal_note_tied = False
        self.outro_delays = 0
        self.key_change_bans = 0

        self.header: list[str] = []
        self.voice: str | None = None
        self.error: str | None = None
        self.outro_source: str | None = None
        self.partial = ""
        self.vocal = 0
        self.ins = 0
        self.meter_switches = 0
        self.injections = 0
        self.ready = False
        self.paired = False
        self.vocal_tie = False
        self.open_tie = False
        self.event: str | None = None

        self.Q_target: float | None = None
        self.Q_total: Fraction | int | None = None
        self.W_close: float | None = None
        self.soft_margin_q: int = 8
        self.earliest_end_q: int = 12
        self.max_outro_bars: int = 8 if self.target_s <= 90 else 12
        self.tempo: int | None = None
        self.unit: Fraction | None = None
        self.active: tuple[int, int] | None = None
        self.elapsed_q = Fraction(0)
        self.meters: dict[str, tuple[int, int]] = {}
        self.end_reason: str | None = None
        self.mask_counts = {"abc_end": 0, "silence": 0, "outro": 0, "meter": 0, "section": 0}

        self.current_section: str | None = None
        self.seen_section = False
        self.section_bars = 0
        self.consec_sung_rest = 0
        self.interlude_count = 0
        self.intro_redirects = 0
        self.interlude_redirects = 0
        self.interlude_exits = 0
        self.repeat_outro_triggers = 0
        self._last_vocal_line: str | None = None
        self._last_pair_key: tuple[str, str] | None = None
        self.consec_repeat_blocks = 0
        self._in_tail = False
        self.clocked = self.mode in ("r12_guard_v12", "r12_guard_v12_flex")
        self._closing_cue_sent = False
        self._last_closing_q: int | None = None
        self._after_closing_cue = False

    @property
    def seen_outro(self) -> bool:
        return self.outro_source is not None

    @property
    def R(self):
        return self.Q_total - self.elapsed_q if self.Q_total is not None else float("inf")

    @property
    def remaining_s(self) -> float:
        if self.Q_total is None or not self.tempo:
            return float("inf")
        return float(self.R) * 60.0 / float(self.tempo)

    def lyrics_mostly_done(self) -> bool:
        return self.target_syllables <= 0 or self.emitted_vocal_notes >= 0.88 * self.target_syllables

    def _rem_syl_per_s(self) -> float:
        rem_syl = max(0.0, float(self.target_syllables) - float(self.emitted_vocal_notes))
        if rem_syl <= 0.0:
            return 0.0
        rs = self.remaining_s
        if rs <= 0.0:
            return float("inf")
        return rem_syl / rs

    def _is_tight_lyrics(self) -> bool:
        if self.target_syllables <= 0:
            return False
        base_tight = (self.target_syllables / max(1.0, self.target_s)) > 1.25
        if base_tight:
            return True
        return (not self.lyrics_mostly_done()) and (self._rem_syl_per_s() > 1.45)

    def _intro_cap(self) -> int | None:
        if not self.duration_control:
            return None
        if self._is_tight_lyrics():
            if self.target_s <= 75:
                return 2
            if self.target_s <= 150:
                return 4
        if "intro" in self.lyric_headers:
            return None
        if self.target_s <= 55:
            return 2
        if self.target_s <= 90:
            return 4
        return None

    def _interlude_cap(self) -> int:
        return 4 if self.target_s <= 90 else 8

    def _max_interludes(self) -> int:
        if self.target_s <= 55:
            return 0 if self._is_tight_lyrics() else 1
        if self.target_s <= 120:
            return 2 if "interlude" in self.lyric_headers else 1
        return 2

    def _interlude_allowed(self) -> bool:
        if self.interlude_count >= self._max_interludes():
            return False
        if self._is_tight_lyrics() and not self.lyrics_mostly_done():
            if not ("interlude" in self.lyric_headers and self._rem_syl_per_s() <= 1.2):
                return False
        if self.R <= self.W_close:
            return False
        if not self.lyrics_mostly_done() and self.R <= 24:
            return False
        return True

    def _max_redirects(self) -> int:
        return 1 if self.target_s <= 90 else 2

    def _max_exits(self) -> int:
        return 1 if self.target_s <= 90 else 2

    def _advance_sung_cursor(self, sec: str) -> None:
        if sec not in SUNG_SECTIONS:
            return
        self.visited_sung_count += 1
        for idx in range(self.sung_cursor, len(self.lyric_order)):
            if self.lyric_order[idx] == sec:
                self.sung_cursor = idx + 1
                return

    def _next_sung_section(self) -> str | None:
        if self.lyric_order and self.sung_cursor < len(self.lyric_order):
            return self.lyric_order[self.sung_cursor]
        if self.lyric_order and self.lyrics_mostly_done():
            return None
        if self.lyric_order:
            return self.lyric_order[-1]
        return "verse" if self.visited_sung_count == 0 else "chorus"

    def _commit_outro(self, source: str) -> str:
        """Atomic outro state mutation (never rolled back)."""
        self.ready = False
        self.outro_source = source
        self.current_section = "outro"
        self.seen_section = True
        self.section_bars = 0
        self.consec_sung_rest = 0
        self.event = "outro"
        self.injections += 1
        return f"%{format_section_cue(self.remaining_s)} outro\n" if self.clocked else "% outro\n"

    def _emit_section(self, name: str) -> str:
        sec = name.lower().replace("prechorus", "pre-chorus")
        if sec == "outro":
            return self._commit_outro("injected")
        self.event = "section_redirect"
        self.injections += 1
        self.current_section = sec
        self.seen_section = True
        self.section_bars = 0
        self.consec_sung_rest = 0
        self.ready = False
        if sec in ("interlude", "instrumental"):
            self.interlude_count += 1
        elif sec in SUNG_SECTIONS:
            self._advance_sung_cursor(sec)
        return f"%{format_section_cue(self.remaining_s)} {sec}\n" if self.clocked else f"% {sec}\n"

    def _closing_cue_if_due(self) -> str:
        """Emit unambiguous standalone `% [end=XXs]\\n` cue in clocked R12 modes."""
        if not self.clocked or not self.ready or self.Q_total is None:
            return ""
        rs = self.remaining_s
        due = (rs <= 8.0) or (self.seen_outro and self.section_bars >= 2 and rs <= 12.0)
        if not due:
            return ""
        q_sec = quantize_left_s(rs)
        if self._last_closing_q == q_sec:
            return ""
        self._last_closing_q = q_sec
        self._closing_cue_sent = True
        self._after_closing_cue = True
        self.event = "closing"
        self.injections += 1
        return format_closing_cue_r12(rs)

    def _header_or_music_line(self, line: str) -> bool:
        self.ready = self.paired = False
        if len(self.header) < 8:
            self.header.append(line)
            if len(self.header) == 8:
                q = re.fullmatch(r"Q:1/4=([1-9]\d*)", self.header[4])
                if not q or not line.startswith("K:") or not self.header[2].startswith("M:"):
                    raise ValueError("bad native header")
                self.tempo = int(q.group(1))
                self.unit = Fraction(self.header[3][2:])
                self.meters = dict.fromkeys(("Vocal", "Ins"), meter_value(self.header[2][2:]))
                self.active = self.meters["Ins"]
                self.Q_target = self.target_s * self.tempo / 60.0
                self.Q_total = max(8, round(Fraction(str(self.target_s)) * self.tempo / 60))
                self.W_close = min(32.0, float(self.Q_total) / 4.0)
                self.soft_margin_q = min(24, max(8, round(0.06 * float(self.Q_total))))
                max_early_q = max(8, round(min(10.0, 0.06 * self.target_s) * self.tempo / 60.0))
                self.earliest_end_q = min(max_early_q, min(36, max(12, round(0.10 * float(self.Q_total)))))
                return True
            return False
        if line.startswith("%"):
            if _OUTRO_LINE_RE.match(line) and not self.seen_outro:
                self.outro_source = "natural"
                self.current_section = "outro"
                self.seen_section = True
                self.section_bars = 0
                self.consec_sung_rest = 0
            return False
        if line in ("V: Vocal", "V: Ins"):
            expected = "Vocal" if self.vocal == self.ins else "Ins"
            if self.voice or line[3:] != expected:
                raise ValueError(f"expected V: {expected}")
            self.voice = expected
            return False
        if not self.voice:
            raise ValueError("missing voice")
        if line.startswith("K:"):
            return False
        if line.startswith("M:"):
            self.meters[self.voice] = meter_value(line[2:])
            return False
        bars = count_bars(line)
        tied = line[:-1].rstrip().endswith("-")
        if self.voice == "Vocal":
            self.vocal += bars
            self.vocal_tie = tied
            self._last_vocal_line = line
        else:
            self.ins += bars
            meter = self.meters["Ins"]
            if self.ins != self.vocal or meter != self.meters["Vocal"]:
                raise ValueError("voices differ in meter or measure count")
            self.meter_switches += int(self.active != meter)
            self.active = meter
            n, d = meter
            self.elapsed_q += Fraction(4 * n * bars, d)
            self.paired = True
            self.ready = not (self.vocal_tie or tied)
            pair_key = (
                re.sub(r"\s+", "", self._last_vocal_line or ""),
                re.sub(r"\s+", "", line),
            )
            if pair_key == self._last_pair_key:
                self.consec_repeat_blocks += 1
            else:
                self._last_pair_key = pair_key
                self.consec_repeat_blocks = 1
        self.voice = None
        return self.paired

    def _ban_boundary_tie(self) -> bool:
        if not self.duration_control or self.Q_total is None:
            return False
        if self.voice == "Vocal":
            thr = 8 if not self.lyrics_mostly_done() else max(16, self.soft_margin_q)
            return self.R <= thr
        if self.voice != "Ins" or self.vocal_tie:
            return False
        needed = self.vocal - self.ins
        if needed <= 0 or _partial_bars(self.partial) < needed - 1:
            return False
        n, d = self.meters["Ins"]
        next_r = self.R - Fraction(4 * n * needed, d)
        if next_r <= max(8, self.soft_margin_q):
            return True
        if self.seen_outro and self.section_bars + needed >= 2 and next_r <= self.earliest_end_q:
            return True
        cap = self._intro_cap()
        if cap is not None and self.current_section == "intro" and self.section_bars + needed >= cap and next_r > self.W_close:
            return True
        if (
            self.current_section in SUNG_SECTIONS
            and self.consec_sung_rest >= 3
            and not self.seen_outro
            and self.interlude_redirects < self._max_redirects()
        ):
            return True
        if (
            self.current_section in ("interlude", "instrumental")
            and self.section_bars + needed >= self._interlude_cap()
            and next_r > self.W_close
            and self.interlude_exits < self._max_exits()
        ):
            return True
        return False

    def _consume(self, line: str) -> str:
        if (
            len(self.header) >= 8
            and self.voice == "Vocal"
            and line
            and not line.startswith(("L:", "Q:", "M:", "K:", "%"))
        ):
            added, self._vocal_note_tied = vocal_notes_in_line(line, self._vocal_note_tied)
            self.emitted_vocal_notes += added

        if len(self.header) >= 8 and line.startswith("%"):
            m = _SECTION_LINE_RE.match(line)
            if m:
                sec = m.group(1).lower().replace("prechorus", "pre-chorus")
                self.current_section = sec
                self.seen_section = True
                self.section_bars = 0
                self.consec_sung_rest = 0
                if sec in ("interlude", "instrumental"):
                    self.interlude_count += 1
                elif sec in SUNG_SECTIONS:
                    self._advance_sung_cursor(sec)

        if len(self.header) >= 8 and line.startswith(("L:", "Q:")):
            self.ready = False
            if line.startswith("L:"):
                self.unit = Fraction(line[2:])
            else:
                match = re.fullmatch(r"Q:1/4=([1-9]\d*)", line)
                if not match:
                    raise ValueError("invalid quarter tempo")
                tempo = int(match.group(1))
                self.Q_total = self.elapsed_q + self.R * Fraction(tempo, self.tempo)
                self.tempo = tempo
            return ""

        prev_ins = self.ins
        is_vocal_music = (
            len(self.header) >= 8
            and self.voice == "Vocal"
            and bool(line)
            and not line.startswith(("L:", "Q:", "M:", "K:", "%"))
        )
        paired = self._header_or_music_line(line)

        # Upgrade 1: Header M: meter lock immediately after T:.
        if (
            not paired
            and len(self.header) == 2
            and self.target_meter
            and not self._injected_meter
            and not self.partial
            and not self.error
        ):
            meter_line = f"M:{self.target_meter}"
            self._header_or_music_line(meter_line)
            if not self.error and len(self.header) == 3:
                self._injected_meter = True
                self.meter_locked = True
                return meter_line + "\n"

        if not paired or self.error:
            if is_vocal_music and self.current_section in SUNG_SECTIONS and not self.error:
                self.consec_sung_rest = _count_bar_rests(line, self.consec_sung_rest)
            return ""

        if self.ins > 0:
            self.open_tie = not self.ready
        bars = self.ins - prev_ins
        if bars > 0:
            self.section_bars += bars

        if not self.duration_control or not self.ready or bars <= 0:
            return ""

        n, d = self.meters["Ins"]
        block_q = Fraction(4 * n * 4, d)

        # 1. Guaranteed outro entry (atomic, NO jump-window skip!).
        if not self.seen_outro:
            close_trigger_q = max(block_q + 4, Fraction(self.soft_margin_q))
            if self.lyrics_mostly_done() and self.R <= close_trigger_q:
                return self._commit_outro("injected")
            if not self.lyrics_mostly_done():
                if self.R <= 8:
                    return self._commit_outro("injected")
                if self.R <= close_trigger_q:
                    self.outro_delays += 1
            if (
                (self.consec_repeat_blocks >= 2 and self.lyrics_mostly_done() and self.R <= max(36, 2.5 * self.soft_margin_q))
                or (self.consec_repeat_blocks >= 3 and self.R <= max(48, 3.0 * self.soft_margin_q))
            ):
                self.repeat_outro_triggers += 1
                return self._commit_outro("injected")

        # 2. Intro cap redirect.
        intro_cap = self._intro_cap()
        if (
            intro_cap is not None
            and self.current_section == "intro"
            and self.section_bars >= intro_cap
            and self.R > self.W_close
            and not self.seen_outro
        ):
            self.intro_redirects += 1
            nxt = self._next_sung_section() or "verse"
            return self._emit_section(nxt)

        # 3. Sung-rest redirect (>=3 consecutive rest bars inside a sung section).
        if (
            self.current_section in SUNG_SECTIONS
            and self.consec_sung_rest >= 3
            and not self.seen_outro
            and self.interlude_redirects < self._max_redirects()
        ):
            if self.R > self.W_close:
                self.interlude_redirects += 1
                if self._interlude_allowed():
                    return self._emit_section("interlude")
                nxt = self._next_sung_section()
                if nxt is None:
                    if self.R <= max(32, 2 * self.soft_margin_q):
                        return self._commit_outro("injected")
                    return self._emit_section("chorus")
                return self._emit_section(nxt)
            return self._commit_outro("injected")

        # 4. Long-interlude exit redirect (monotonic next unvisited section).
        if (
            self.current_section in ("interlude", "instrumental")
            and self.section_bars >= self._interlude_cap()
            and self.R > self.W_close
            and not self.seen_outro
            and self.interlude_exits < self._max_exits()
        ):
            self.interlude_exits += 1
            nxt = self._next_sung_section()
            if nxt is None:
                if self.R <= max(32, 2 * self.soft_margin_q):
                    return self._commit_outro("injected")
                return self._emit_section("chorus")
            return self._emit_section(nxt)

        return self._closing_cue_if_due()

    def feed(self, piece: str) -> str:
        """Consume newly generated text, returning any forced suffix to inject."""
        self.event = None
        if self.error or not piece:
            return ""
        self._after_closing_cue = False
        if (
            self.clocked
            and not self.partial
            and piece == "%"
            and len(self.header) >= 8
            and self.Q_total is not None
            and not self.open_tie
            and not self.voice
        ):
            self.partial = "%"
            self.ready = False
            self.event = "section_cue"
            self.injections += 1
            return format_section_cue(self.remaining_s)
        self.partial += piece
        self.ready = False
        try:
            while "\n" in self.partial:
                line, self.partial = self.partial.split("\n", 1)
                forced = self._consume(line.rstrip("\r"))
                if forced:
                    if self.partial:
                        raise ValueError("BPE token crosses guard boundary")
                    return forced
            if self.partial:
                self.ready = False
        except (ValueError, OverflowError, ZeroDivisionError) as exc:
            self.error, self.ready = str(exc), False
        return ""

    def _eos_eligible(self) -> bool:
        """Require clean paired barline boundary for every sampled EOS."""
        if not self.duration_control:
            return True
        if self.error or self.partial or not self.ready or self.voice is not None:
            return False
        if self.seen_outro and self.section_bars >= 2 and self.R <= self.earliest_end_q:
            return True
        if self.lyrics_mostly_done() and self.R <= self.soft_margin_q:
            return True
        return False

    def mask_end(self, step: int, limit: int) -> bool:
        self._in_tail = step >= limit - 128
        if not self.duration_control or self.error:
            return False
        if self._in_tail:
            # Safety valve releases ABC_END only; terminal outro & K: bans stay active.
            return False
        return not self._eos_eligible()

    def bans(self, vocab: dict[str, tuple[int, ...]]) -> tuple[int, ...]:
        """Return token IDs disallowed at the current decoding boundary."""
        if self.error or len(self.header) < 8:
            return ()
        ids: set[int] = set()

        # Terminal outro lock persists even inside the final 128-token tail.
        if self.duration_control and self.seen_outro and self.voice is None and self.partial == "":
            ids.update(vocab.get("percent_all", ()))
        elif self.clocked and self.voice is None and self.partial == "":
            ids.update(vocab.get("percent_cross", ()))

        # Mid-song K: ban persists even inside the final 128-token tail.
        if self.voice and self.partial == "":
            ids.update(vocab.get("key_change", ()))
            self.key_change_bans += 1
            if self.duration_control and not self._in_tail:
                ids.update(vocab.get("meter", ()))

        # Defense-in-depth: forbid bare section names right after standalone `% [end=XXs]\n`.
        if self.clocked and self._after_closing_cue and self.voice is None and self.partial == "":
            for k in ("verse", "chorus", "pre-chorus", "bridge", "intro", "interlude", "outro", "silence"):
                ids.update(vocab.get(k, ()))

        if self._in_tail:
            return tuple(sorted(ids))

        if self.partial.startswith("%") and not self.partial[1:].strip():
            early = (
                (self.R > self.W_close) or (not self.lyrics_mostly_done() and self.R > 8)
                if self.duration_control
                else False
            )
            ids.update(_SILENCE_TOKEN_IDS + (_OUTRO_TOKEN_IDS if early else ()))
            for name in (*self.forbidden, "silence", *(("outro",) if early else ())):
                ids.update(vocab.get(name, ()))
            if self.seen_outro:
                for k in ("verse", "chorus", "pre-chorus", "bridge", "intro", "interlude", "outro"):
                    ids.update(vocab.get(k, ()))
            if self.seen_section or self.ins > 0:
                ids.update(vocab.get("intro", ()))
            if self.current_section in ("interlude", "instrumental"):
                ids.update(vocab.get("interlude", ()))
            if self.duration_control and not self._interlude_allowed():
                ids.update(vocab.get("interlude", ()))
            return tuple(sorted(ids))

        if self.duration_control and self._ban_boundary_tie():
            ids.update(vocab.get("tie", ()))
        return tuple(sorted(ids))

    def mask(self, scores, step: int, limit: int, vocab: dict[str, tuple[int, ...]]) -> None:
        if self.mask_end(step, limit):
            scores[..., ABC_END] = -float("inf")
            self.mask_counts["abc_end"] += 1
        banned = self.bans(vocab)
        if banned:
            scores[..., list(banned)] = -float("inf")
            if self.partial.startswith("%"):
                self.mask_counts["silence"] += 1
                self.mask_counts["outro"] += int(self.R > self.W_close)
                self.mask_counts["section"] += int(bool(self.forbidden))
            else:
                self.mask_counts["meter"] += 1

    def sampled_end(self, step: int, limit: int) -> None:
        if self.error:
            self.end_reason = "error_release"
        elif self.duration_control and step >= limit - 128 and not self._eos_eligible():
            self.end_reason = "safety_valve"
        else:
            self.end_reason = "sampled_abc_end"

    def force_end(self) -> bool:
        """Delayed guillotine safety floor — fires only after outro gave eligible EOS draws."""
        if not self.duration_control:
            return False
        if self.error or self.partial or not self.ready or self.voice is not None:
            return False
        if self.seen_outro:
            return self.section_bars >= 2 and (
                self.R <= -self.soft_margin_q or self.section_bars >= self.max_outro_bars
            )
        return self.R <= -2 * self.soft_margin_q

    def report(self) -> dict:
        return {
            "mode": self.mode,
            "Q_target": self.Q_target,
            "Q_total": float(self.Q_total) if self.Q_total is not None else None,
            "elapsed_q": float(self.elapsed_q),
            "clock_injections": self.injections,
            "meter_switches": self.meter_switches,
            "bars": self.ins,
            "mask_counts": dict(self.mask_counts),
            "seen_outro": self.seen_outro,
            "outro_source": self.outro_source,
            "guard_error": self.error,
            "end_reason": self.end_reason or "token_limit",
            "clean_end": self.ready,
            "intro_redirects": self.intro_redirects,
            "interlude_redirects": self.interlude_redirects,
            "interlude_exits": self.interlude_exits,
            "interlude_count": self.interlude_count,
            "meter_locked": self.meter_locked,
            "target_meter": self.target_meter,
            "emitted_vocal_notes": self.emitted_vocal_notes,
            "target_syllables": self.target_syllables,
            "outro_delays": self.outro_delays,
            "key_change_bans": self.key_change_bans,
            "consec_repeat_blocks": self.consec_repeat_blocks,
            "repeat_outro_triggers": self.repeat_outro_triggers,
            "soft_margin_q": self.soft_margin_q,
            "clocked": self.clocked,
            "closing_cue_sent": self._closing_cue_sent,
        }


class GuardV9Flex(GuardV9):
    """Guard-v9 with ±5% (cap 10s) seconds-based budgets and lyric-first outro delay."""

    def __init__(
        self,
        target_s: float,
        mode: str = "base_guard_v9_flex",
        lyrics: str = "",
        style: str = "",
        use_section_guard: bool = True,
    ):
        super().__init__(target_s, mode=mode, lyrics=lyrics, style=style, use_section_guard=use_section_guard)
        self.tol_s = flex_tol_s(self.target_s)
        self.elastic_s = min(4.0, 0.03 * self.target_s)
        self.flex_q = 8

    def _update_flex_budgets(self) -> None:
        self.tol_s = flex_tol_s(self.target_s)
        self.elastic_s = min(4.0, 0.03 * self.target_s)
        self.flex_q = max(4, round(self.tol_s * self.tempo / 60.0))
        self.soft_margin_q = max(4, round((self.tol_s + self.elastic_s) * self.tempo / 60.0))
        self.earliest_end_q = max(
            self.soft_margin_q + 4,
            round((self.tol_s + self.elastic_s + 2.0) * self.tempo / 60.0),
        )
        self.W_close = max(float(self.earliest_end_q), min(48.0, float(self.Q_total) / 4.0))

    def _header_or_music_line(self, line: str) -> bool:
        paired = super()._header_or_music_line(line)
        if paired and len(self.header) == 8 and self.ins == 0 and self.tempo:
            self._update_flex_budgets()
        return paired

    def _consume(self, line: str) -> str:
        if (
            len(self.header) >= 8
            and self.voice == "Vocal"
            and line
            and not line.startswith(("L:", "Q:", "M:", "K:", "%"))
        ):
            added, self._vocal_note_tied = vocal_notes_in_line(line, self._vocal_note_tied)
            self.emitted_vocal_notes += added

        if len(self.header) >= 8 and line.startswith("%"):
            m = _SECTION_LINE_RE.match(line)
            if m:
                sec = m.group(1).lower().replace("prechorus", "pre-chorus")
                self.current_section = sec
                self.seen_section = True
                self.section_bars = 0
                self.consec_sung_rest = 0
                if sec in ("interlude", "instrumental"):
                    self.interlude_count += 1
                elif sec in SUNG_SECTIONS:
                    self._advance_sung_cursor(sec)

        if len(self.header) >= 8 and line.startswith(("L:", "Q:")):
            self.ready = False
            if line.startswith("L:"):
                self.unit = Fraction(line[2:])
            else:
                match = re.fullmatch(r"Q:1/4=([1-9]\d*)", line)
                if not match:
                    raise ValueError("invalid quarter tempo")
                tempo = int(match.group(1))
                self.Q_total = self.elapsed_q + self.R * Fraction(tempo, self.tempo)
                self.tempo = tempo
                self._update_flex_budgets()
            return ""

        prev_ins = self.ins
        is_vocal_music = (
            len(self.header) >= 8
            and self.voice == "Vocal"
            and bool(line)
            and not line.startswith(("L:", "Q:", "M:", "K:", "%"))
        )
        paired = self._header_or_music_line(line)

        if (
            not paired
            and len(self.header) == 2
            and self.target_meter
            and not self._injected_meter
            and not self.partial
            and not self.error
        ):
            meter_line = f"M:{self.target_meter}"
            self._header_or_music_line(meter_line)
            if not self.error and len(self.header) == 3:
                self._injected_meter = True
                self.meter_locked = True
                return meter_line + "\n"

        if not paired or self.error:
            if is_vocal_music and self.current_section in SUNG_SECTIONS and not self.error:
                self.consec_sung_rest = _count_bar_rests(line, self.consec_sung_rest)
            return ""

        if self.ins > 0:
            self.open_tie = not self.ready
        bars = self.ins - prev_ins
        if bars > 0:
            self.section_bars += bars

        if not self.duration_control or not self.ready or bars <= 0:
            return ""

        n, d = self.meters["Ins"]
        block_q = Fraction(4 * n * 4, d)

        if not self.seen_outro:
            close_trigger_q = max(block_q + 4, Fraction(self.flex_q))
            if self.lyrics_mostly_done() and self.R <= close_trigger_q:
                return self._commit_outro("injected")
            if not self.lyrics_mostly_done():
                if self.remaining_s <= -0.5 * self.tol_s:
                    return self._commit_outro("injected")
                if self.R <= close_trigger_q:
                    self.outro_delays += 1
            if (
                (self.consec_repeat_blocks >= 2 and self.lyrics_mostly_done() and self.R <= max(36, 2.5 * self.soft_margin_q))
                or (self.consec_repeat_blocks >= 3 and self.R <= max(48, 3.0 * self.soft_margin_q))
            ):
                self.repeat_outro_triggers += 1
                return self._commit_outro("injected")

        intro_cap = self._intro_cap()
        if (
            intro_cap is not None
            and self.current_section == "intro"
            and self.section_bars >= intro_cap
            and self.R > self.W_close
            and not self.seen_outro
        ):
            self.intro_redirects += 1
            nxt = self._next_sung_section() or "verse"
            return self._emit_section(nxt)

        if (
            self.current_section in SUNG_SECTIONS
            and self.consec_sung_rest >= 3
            and not self.seen_outro
            and self.interlude_redirects < self._max_redirects()
        ):
            if self.R > self.W_close:
                self.interlude_redirects += 1
                if self._interlude_allowed():
                    return self._emit_section("interlude")
                nxt = self._next_sung_section()
                if nxt is None:
                    if self.R <= max(32, 2 * self.soft_margin_q):
                        return self._commit_outro("injected")
                    return self._emit_section("chorus")
                return self._emit_section(nxt)
            return self._commit_outro("injected")

        if (
            self.current_section in ("interlude", "instrumental")
            and self.section_bars >= self._interlude_cap()
            and self.R > self.W_close
            and not self.seen_outro
            and self.interlude_exits < self._max_exits()
        ):
            self.interlude_exits += 1
            nxt = self._next_sung_section()
            if nxt is None:
                if self.R <= max(32, 2 * self.soft_margin_q):
                    return self._commit_outro("injected")
                return self._emit_section("chorus")
            return self._emit_section(nxt)

        return self._closing_cue_if_due()

    def report(self) -> dict:
        out = super().report()
        out.update(tol_s=self.tol_s, flex_q=self.flex_q, elastic_s=self.elastic_s)
        return out


class GuardV12(GuardV9):
    """Clocked Guard-v12 emitting `% [left=XXs]` section cues and `% [end=XXs]` closing cues."""

    def __init__(
        self,
        target_s: float,
        mode: str = "r12_guard_v12",
        lyrics: str = "",
        style: str = "",
        use_section_guard: bool = True,
    ):
        super().__init__(target_s, mode=mode, lyrics=lyrics, style=style, use_section_guard=use_section_guard)


class GuardV12Flex(GuardV9Flex):
    """Clocked Guard-v12-Flex (±5%, cap 10s) emitting `% [left=XXs]` and `% [end=XXs]` cues."""

    def __init__(
        self,
        target_s: float,
        mode: str = "r12_guard_v12_flex",
        lyrics: str = "",
        style: str = "",
        use_section_guard: bool = True,
    ):
        super().__init__(target_s, mode=mode, lyrics=lyrics, style=style, use_section_guard=use_section_guard)


GuardV8 = GuardV9


# ---------------------------------------------------------------------------
# Prompts, Stage-2 T4 limits & zero-peft native LoRA adapter context
# ---------------------------------------------------------------------------


def duration_prompt_ids(
    style: str,
    lyrics: str,
    tokenizer,
    target_s: float | None = None,
    cot: str = "full",
) -> list[int]:
    """Build Stage-1 prompt token IDs (native when target_s is None, unclocked [Duration] otherwise)."""
    if target_s is None:
        req = SongRequest(style=style, lyrics=lyrics, cot=cot)
        return token_prefixes(req, tokenizer)
    if cot not in INSTRUCTIONS:
        raise ValueError(f"cot must be one of {tuple(INSTRUCTIONS)}, got {cot!r}")
    dur = int(round(float(target_s)))
    prompt = f"{INSTRUCTIONS[cot]}\n[Duration]\n{dur}s\n[Tags]\n{style}\n[Lyrics]\n{lyrics}\n"
    return [EOD] + tokenizer.encode(prompt) + [ABC_START]


def t4_frame_limits(t_abc_s: float, target_s: float | None = None) -> tuple[int, int]:
    """Compute product-contract anchored Stage-2 semantic frame window [min_frames, max_frames] at 25 Hz."""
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


t4_frame_limits_v11 = t4_frame_limits


def t4_frame_limits_flex(t_abc_s: float, target_s: float | None = None) -> tuple[int, int]:
    """Product-contract anchored Stage-2 T4 window for ±5% (cap 10s) flex mode."""
    t = float(t_abc_s)
    lo = t - min(6.0, 0.05 * t)
    hi = t + min(8.0, 0.06 * t)
    if target_s is not None:
        tgt = float(target_s)
        tol = flex_tol_s(tgt)
        lo = max(lo, min(t - 2.0, tgt - tol))
        hi = min(hi, max(t + 2.5, tgt + tol))
    if hi <= lo:
        hi = lo + 0.5
    return math.ceil((48000 * lo + 64) / 1920), math.floor((48000 * hi + 64) / 1920)


def apply_cosine_fadeout(audio, sample_rate: int = 48000, fade_s: float = 1.5):
    """Apply a smooth half-cosine fadeout on the last `fade_s` seconds (only for forced T4 cuts)."""
    n_fade = min(len(audio), int(round(sample_rate * fade_s)))
    if n_fade <= 1:
        return audio
    if isinstance(audio, list):
        ramp = [0.5 * (1.0 + math.cos(math.pi * i / (n_fade - 1))) for i in range(n_fade)]
        out = [row[:] if isinstance(row, list) else row for row in audio]
        start = len(out) - n_fade
        for i, r in enumerate(ramp):
            idx = start + i
            if isinstance(out[idx], list):
                out[idx] = [v * r for v in out[idx]]
            else:
                out[idx] = out[idx] * r
        return out
    import numpy as np

    out = audio.copy()
    ramp = 0.5 * (1.0 + np.cos(np.linspace(0.0, math.pi, n_fade, dtype=np.float32)))
    if out.ndim == 2:
        out[-n_fade:] *= ramp[:, None]
    else:
        out[-n_fade:] *= ramp
    return out


def parse_lora_tensor_key(key: str) -> tuple[str, str]:
    """Map a PEFT LoRA safetensors key to `(native_module_path, 'A'|'B')`."""
    match = _LORA_KEY_RE.fullmatch(key)
    if match is None:
        raise ValueError(f"Unexpected LoRA tensor key: {key!r}")
    return match.group(1), match.group(2)


def resolve_adapter_dir(adapter_path: str | Path | None = None, *, mode: str = "lora_guard_v9") -> Path:
    """Resolve adapter shorthand (`r12d`/`r12c`/`r10c`), local dir, mode default, or HF repo ID."""
    if adapter_path is None:
        return default_r12d_adapter() if mode in ("r12_guard_v12", "r12_guard_v12_flex") else default_r10c_adapter()
    if isinstance(adapter_path, str):
        alias = adapter_path.strip().lower()
        if alias == "r12d":
            return default_r12d_adapter()
        if alias == "r12c":
            return default_r12c_adapter()
        if alias == "r10c":
            return default_r10c_adapter()
    candidate = Path(adapter_path)
    if candidate.is_dir():
        return candidate
    from huggingface_hub import snapshot_download

    downloaded = snapshot_download(
        str(adapter_path),
        allow_patterns=["adapter_config.json", "adapter_model.safetensors"],
    )
    return Path(downloaded)


@contextmanager
def lora_stage1_context(model, adapter_path: str | Path | None = None, *, mode: str = "lora_guard_v9"):
    """Temporarily merge a LoRA safetensors adapter into `model` for Stage-1, then restore bit-for-bit.

    Zero `peft` runtime dependency. Keeps full `GraphAR`/`BatchGraphAR` fused-projection
    compatibility during Stage-1 and restores 100% pure frozen Base weights for Stage-2/NAR.
    """
    import torch
    from safetensors.torch import load_file

    adapter_dir = resolve_adapter_dir(adapter_path, mode=mode)
    cfg = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
    r = int(cfg["r"])
    alpha = float(cfg["lora_alpha"])
    use_rslora = bool(cfg.get("use_rslora", False))
    fan_in_fan_out = bool(cfg.get("fan_in_fan_out", False))
    scale = alpha / (math.sqrt(r) if use_rslora else float(r))

    raw_tensors = load_file(str(adapter_dir / "adapter_model.safetensors"), device="cpu")
    grouped: dict[str, dict[str, object]] = {}
    for key, tensor in raw_tensors.items():
        mod_path, which = parse_lora_tensor_key(key)
        grouped.setdefault(mod_path, {})[which] = tensor

    backups: list[tuple[object, object]] = []
    try:
        with torch.no_grad():
            for mod_path, pair in sorted(grouped.items()):
                if "A" not in pair or "B" not in pair:
                    raise ValueError(f"Incomplete LoRA pair for module {mod_path!r}")
                module = model.get_submodule(mod_path)
                if not isinstance(module, torch.nn.Linear):
                    raise TypeError(f"Expected nn.Linear for {mod_path!r}, got {type(module).__name__}")
                param = module.weight
                backups.append((param, param.detach().cpu().clone()))
                delta = (pair["B"].float() @ pair["A"].float()) * scale
                if fan_in_fan_out:
                    delta = delta.T
                param.data.copy_((param.data.float() + delta.to(param.device)).to(param.dtype))
        yield adapter_dir
    finally:
        with torch.no_grad():
            for param, orig in backups:
                param.data.copy_(orig.to(device=param.device, dtype=param.dtype))


# ---------------------------------------------------------------------------
# Stage-1 guarded planning, Stage-2 T4 semantic decoding, and E2E helper
# ---------------------------------------------------------------------------


@dataclass
class DurationPlanResult:
    plan: object  # yue2.pipeline.SymbolicPlan
    mode: str
    target_s: float
    t_abc_s: float | None
    bpm: int | None
    bpm_polished: bool
    abc_valid: bool
    score: float
    diagnostics: dict
    candidates: list[dict] = field(default_factory=list)


def _inject_kv(graph, row: int, pos: int, ids: list[int]):
    """Append forced tokens into a GraphAR/BatchGraphAR row's static KV cache."""
    import torch
    from .modeling_yue2 import StaticKVCache

    class _RowCache(StaticKVCache):
        def __init__(self):
            self.key_cache = [k[row:row + 1].transpose(1, 2) for k in graph.keys]
            self.value_cache = [v[row:row + 1].transpose(1, 2) for v in graph.values]
            self.num_layers = len(self.key_cache)
            self.max_seq_len = graph.capacity
            self._seen_tokens = pos

    cache = _RowCache()
    if pos + len(ids) > min(CONTEXT, graph.capacity):
        raise ValueError("Forced guard injection would overflow static KV cache")
    output = graph.model(
        torch.tensor([ids], device=graph.device),
        past_key_values=cache,
        use_cache=True,
        logits_to_keep=1,
    )
    if cache.get_seq_length() != pos + len(ids):
        raise RuntimeError("Incremental prefill did not consume all forced guard tokens")
    graph.positions[row].add_(len(ids))
    return output.logits[0, -1]


def _make_abc_allowed_mask(vocab_size: int, device):
    import torch

    mask = torch.full((1, vocab_size), float("-inf"), dtype=torch.float32, device=device)
    mask[0, :EOD] = 0.0
    mask[0, ABC_END] = 0.0
    return mask


def _fast_sample_abc(scores, sampling, history: list[int], step: int, generator, allowed_mask):
    """Exact lossless ABC sampling (sparse penalty + top-k then top-p)."""
    import torch

    work = scores.float() + allowed_mask
    if step < sampling.min_tokens:
        work[0, ABC_END] = -float("inf")
    if sampling.repetition_penalty != 1.0 and history:
        counts = Counter(history[-sampling.penalty_window:])
        ids = torch.tensor(list(counts.keys()), dtype=torch.long, device=work.device)
        freqs = torch.tensor(list(counts.values()), dtype=torch.float32, device=work.device)
        alpha = sampling.repetition_penalty ** freqs
        vals = work[0, ids]
        work[0, ids] = torch.where(vals < 0, vals * alpha, vals / alpha)
    if sampling.temperature == 0:
        return work.argmax(-1).reshape(())
    if sampling.temperature != 1:
        work = work / sampling.temperature
    k = min(sampling.top_k, work.shape[-1])
    thr = work.topk(k, dim=-1).values[0, -1]
    cand_idx = torch.nonzero(work[0] >= thr, as_tuple=True)[0]
    top_vals, order = work[0, cand_idx].sort(descending=True)
    top_idx = cand_idx.index_select(0, order)
    if sampling.top_p < 1:
        probs = top_vals.softmax(-1)
        removed = probs.cumsum(-1) - probs > sampling.top_p
        removed[:1] = False
        top_vals = top_vals.masked_fill(removed, -float("inf"))
    probs = top_vals.softmax(-1)
    draw = torch.multinomial(probs, 1, generator=generator)
    return top_idx.index_select(0, draw).reshape(())


def _admit_batch_size(model, prefixes: list[list[int]], capacity: int) -> int:
    from .batching import batch_memory_estimate

    for size in range(len(prefixes), 0, -1):
        group = prefixes[:size]
        if max(map(len, group)) + capacity > CONTEXT:
            raise ValueError("Prefix + Guard-v9 generation budget exceeds model context")
        estimate = batch_memory_estimate(model, group, capacity)
        if estimate["allowed"]:
            return size
    raise MemoryError("Even a single sequence failed AR memory admission for Guard-v9")


def _decode_chunk(
    model,
    tokenizer,
    vocab: dict[str, tuple[int, ...]],
    style: str,
    lyrics: str,
    target_s: float,
    mode: str,
    prefixes: list[list[int]],
    seeds: list[int],
    sampling,
    *,
    use_section_guard: bool,
    polish: bool,
    track_nll: bool,
    capture: bool,
) -> list[dict]:
    import torch
    from torch.nn import functional as F
    from .batching import BatchGraphAR
    from .cuda_graph import GraphAR

    n = len(prefixes)
    unmasked = replace(sampling, min_tokens=0)
    limit = sampling.max_tokens
    is_clocked = mode in ("r12_guard_v12", "r12_guard_v12_flex")
    is_flex = mode in ("base_guard_v9_flex", "r12_guard_v12_flex")
    capacity = limit + (512 if is_clocked else 256)
    guard_cls = (
        GuardV12Flex if mode == "r12_guard_v12_flex"
        else GuardV12 if mode == "r12_guard_v12"
        else GuardV9Flex if mode == "base_guard_v9_flex"
        else GuardV9
    )
    guards = [guard_cls(target_s, mode, lyrics, style=style, use_section_guard=use_section_guard) for _ in range(n)]
    device = next(model.parameters()).device
    rng_device = device if device.type in {"cpu", "cuda"} else torch.device("cpu")
    generators = [torch.Generator(device=rng_device).manual_seed(s) for s in seeds]
    sequences: list[list[int]] = [[] for _ in range(n)]
    forced_tokens = [0] * n
    stops: list[str | None] = [None] * n
    counts = [0] * n
    pieces: dict[int, str] = {}
    suffixes: dict[str, list[int]] = {}
    allowed_mask = _make_abc_allowed_mask(model.config.vocab_size, device)
    fuse = capture and device.type == "cuda" and all(m.bias is None for l in model.model.layers for m in (l.self_attn.q_proj, l.self_attn.k_proj, l.self_attn.v_proj, l.mlp.gate_proj, l.mlp.up_proj))

    start = time.perf_counter()
    with torch.inference_mode():
        totals = torch.zeros(n, device=device, dtype=torch.float32) if track_nll else None
        prev_active = None
        indices = None
        graph_cls = BatchGraphAR if n > 1 else GraphAR
        graph = graph_cls(model, prefixes, capacity, capture=capture, fuse_projections=fuse)
        try:
            logits = graph.prefill()
            for step in range(limit):
                active = []
                tokens = [0] * n
                pending: dict[int, tuple[int, list[int]]] = {}
                for i in range(n):
                    if stops[i]:
                        continue
                    g = guards[i]
                    if g.force_end():
                        tokens[i] = ABC_END
                        g.end_reason = stops[i] = "aligned_abc_end"
                        continue
                    active.append(i)
                if not active:
                    break
                raw_lp = None
                if track_nll:
                    if active != prev_active:
                        indices = torch.tensor(active, device=logits.device)
                        prev_active = active
                    raw = logits if len(active) == n else logits.index_select(0, indices)
                    raw_lp = F.log_softmax(raw.float(), dim=-1)
                    del raw
                draws = []
                for i in active:
                    scores = logits[i:i + 1]
                    g = guards[i]
                    if g.guarded:
                        g.mask(scores, step, limit, vocab)
                    params = unmasked if g.error else sampling
                    draws.append(_fast_sample_abc(scores, params, sequences[i], step, generators[i], allowed_mask))
                sampled = torch.stack(draws)
                if track_nll:
                    nll = -raw_lp.gather(1, sampled[:, None]).squeeze(1)
                    totals.index_add_(0, indices, nll)
                    del raw_lp
                for i, t in zip(active, sampled.tolist()):
                    counts[i] += 1
                    tokens[i] = t
                    g = guards[i]
                    if t == ABC_END:
                        g.sampled_end(step, limit)
                        stops[i] = g.end_reason
                        continue
                    sequences[i].append(t)
                    if t not in pieces:
                        pieces[t] = tokenizer.decode([t])
                    suffix = g.feed(pieces[t])
                    if suffix:
                        if suffix not in suffixes:
                            suffixes[suffix] = tokenizer.encode(suffix)
                        ids = suffixes[suffix]
                        pos = len(prefixes[i]) + len(sequences[i])
                        if pos + len(ids) + limit - step - 1 > graph.capacity:
                            raise ValueError("Forced guard injection would exhaust graph capacity")
                        pending[i] = (pos, ids)
                        sequences[i].extend(ids)
                        forced_tokens[i] += len(ids)
                if all(stops) or step + 1 == limit:
                    break
                if n > 1:
                    logits = graph.step_batch(torch.tensor(tokens, device=graph.device)[:, None])
                else:
                    logits = graph.step(tokens[0])
                for i, (pos, ids) in pending.items():
                    logits[i].copy_(_inject_kv(graph, i, pos, ids))
        finally:
            graph.close()

    elapsed = time.perf_counter() - start
    sums = totals.tolist() if totals is not None else None
    results: list[dict] = []
    for i in range(n):
        ids, g, forced, stop = sequences[i], guards[i], forced_tokens[i], stops[i]
        row = describe_abc(tokenizer.decode(ids), stop is None, **g.report(), forced_tokens=forced, tokens=len(ids))
        polished = False
        if polish and mode != "nat_clean" and row["abc_valid"]:
            polish_fn = polish_bpm_flex if is_flex else polish_bpm
            new_abc, new_bpm, new_t_abc, polished = polish_fn(row["stripped_abc"], target_s)
            if polished:
                row["pre_polish_bpm"] = row["bpm"]
                row["pre_polish_s"] = row["T_abc"]
                row["stripped_abc"] = new_abc
                row["bpm"] = new_bpm
                row["T_abc"] = new_t_abc
        row["bpm_polished"] = polished
        row["intervention"] = polished or g.outro_source == "injected" or stop == "aligned_abc_end"
        row["mean_base_nll"] = sums[i] / counts[i] if (sums is not None and counts[i]) else None
        row["note_syl_ratio"] = note_syl_ratio(lyrics, row["stripped_abc"]) if row["abc_valid"] else 0.0
        row["meter_match"] = meter_matches(style, row["stripped_abc"]) if row["abc_valid"] else False
        row["bpm_1x_match"] = bpm_1x_matches(style, row["stripped_abc"]) if row["abc_valid"] else False
        row["bpm_match"] = bpm_matches(style, row["stripped_abc"]) if row["abc_valid"] else False
        if row["abc_valid"]:
            os_info = outro_stats(row["stripped_abc"])
            row["sec_after_outro"] = os_info["sec_after_outro"]
            row["outro_bars"] = os_info["outro_bars"]
            row["outro_vocal_bars"] = os_info["outro_vocal_bars"]
            row["last_bar_has_vocal"] = last_bar_has_vocal(row["stripped_abc"])
            row["interlude_count"] = interlude_count(row["stripped_abc"])
            row["max_consec_repeat_blocks"] = max_consec_repeat_blocks(row["stripped_abc"])
            row["missing_sung_sections"] = missing_sung_sections(lyrics, row["stripped_abc"])
            m1, m2 = vocal_motif_loops(row["stripped_abc"])
            row["vocal_motif_1bar_max"] = m1
            row["vocal_motif_2bar_max"] = m2
        else:
            row["sec_after_outro"] = False
            row["outro_bars"] = 0
            row["outro_vocal_bars"] = 0
            row["last_bar_has_vocal"] = False
            row["interlude_count"] = 0
            row["max_consec_repeat_blocks"] = 0
            row["missing_sung_sections"] = True
            row["vocal_motif_1bar_max"] = 0
            row["vocal_motif_2bar_max"] = 0
        row["seed"] = seeds[i]
        row["seconds"] = elapsed
        row["aesthetic_bo_score_v10"] = aesthetic_bo_score_v10(target_s, style, lyrics, row)
        row["aesthetic_bo_score_v11"] = aesthetic_bo_score_v11(target_s, style, lyrics, row)
        row["aesthetic_bo_score_flex"] = aesthetic_bo_score_flex(target_s, style, lyrics, row)
        row["aesthetic_bo_score_v12"] = aesthetic_bo_score_v12(target_s, style, lyrics, row, flex=is_flex)
        results.append(row)
    return results


def plan_with_duration(
    pipe,
    style: str,
    lyrics: str,
    target_s: float,
    *,
    mode: str = "base_guard_v9",
    adapter_path: str | Path | None = None,
    num_candidates: int | None = None,
    conditional_bo2: bool | None = None,
    seed: int = 831001,
    cot: str = "full",
    request_id: str = "song",
    abc_sampling=None,
    use_section_guard: bool = True,
    polish: bool = True,
) -> DurationPlanResult:
    """Run Stage-1 Guard-v9 planning with optional bundled R10-C LoRA, BoN, and conditional Bo2."""
    from .pipeline import SymbolicPlan

    mode = _normalize_mode(mode)
    if pipe.backend == "vllm":
        raise ValueError("Duration-controlled decoding requires backend='torch' or 'torch-eager'")
    is_flex = mode in ("base_guard_v9_flex", "r12_guard_v12_flex")
    uses_lora = mode in ("lora_guard_v9", "r12_guard_v12", "r12_guard_v12_flex")
    is_clocked = mode in ("r12_guard_v12", "r12_guard_v12_flex")
    if num_candidates is None:
        num_candidates = 4 if mode in ("base_guard_v9", "base_guard_v9_flex") else 1
    if num_candidates < 1:
        raise ValueError("num_candidates must be >= 1")
    if conditional_bo2 is None:
        conditional_bo2 = mode == "lora_guard_v9" and num_candidates == 1

    sampling = resolve_sampling(abc_sampling, pipe.generation_config.abc)
    tok = pipe.tokenizer
    vocab = build_guard_vocab(tok)
    duration_prompt = uses_lora
    prefix = duration_prompt_ids(style, lyrics, tok, target_s if duration_prompt else None, cot=cot)
    seeds = [int(seed) + 1000 * k for k in range(num_candidates)]
    track_nll = num_candidates > 1 or conditional_bo2
    capture = pipe.backend != "torch-eager" and pipe.device.type == "cuda"
    cap_extra = 512 if is_clocked else 256

    model = pipe._load_model()
    ctx = lora_stage1_context(model, adapter_path, mode=mode) if uses_lora else nullcontext()
    candidates: list[dict] = []
    bo2_retried = False
    started = time.perf_counter()
    with ctx:
        cursor = 0
        while cursor < num_candidates:
            rem_prefixes = [prefix] * (num_candidates - cursor)
            chunk_n = _admit_batch_size(model, rem_prefixes, sampling.max_tokens + cap_extra)
            chunk_rows = _decode_chunk(
                model,
                tok,
                vocab,
                style,
                lyrics,
                float(target_s),
                mode,
                rem_prefixes[:chunk_n],
                seeds[cursor:cursor + chunk_n],
                sampling,
                use_section_guard=use_section_guard,
                polish=polish,
                track_nll=track_nll,
                capture=capture,
            )
            candidates.extend(chunk_rows)
            cursor += chunk_n
        if conditional_bo2 and len(candidates) == 1 and needs_bo2_retry(candidates[0]):
            bo2_retried = True
            retry_rows = _decode_chunk(
                model,
                tok,
                vocab,
                style,
                lyrics,
                float(target_s),
                mode,
                [prefix],
                [int(seed) + 1000],
                sampling,
                use_section_guard=use_section_guard,
                polish=polish,
                track_nll=track_nll,
                capture=capture,
            )
            candidates.extend(retry_rows)

    score_key = "aesthetic_bo_score_v12" if (is_flex or is_clocked) else "aesthetic_bo_score_v11"
    best = min(candidates, key=lambda r: r[score_key])
    best_diag = {**best, "bo2_retried": bo2_retried}
    best_abc = best.get("stripped_abc") or ""
    # Stage-2 always runs on the unmodified native prompt prefix (no [Duration] header).
    if best_abc.strip():
        abc_ids = tok.encode(best_abc)
        native_req = SongRequest(style=style, lyrics=lyrics, cot=cot, seed=int(seed), id=request_id, abc=best_abc)
        native_prefix = token_prefixes(native_req, tok, abc_ids)
    else:
        abc_ids = []
        native_req = SongRequest(style=style, lyrics=lyrics, cot=cot, seed=int(seed), id=request_id)
        native_prefix = token_prefixes(native_req, tok)
    timing = {
        "seconds": time.perf_counter() - started,
        "output_tokens": best.get("tokens", 0),
        "num_candidates": len(candidates),
        "bo2_retried": bo2_retried,
        "mode": mode,
    }
    plan = SymbolicPlan(native_req, best_abc or None, abc_ids, native_prefix, timing, bool(best.get("truncated")))
    return DurationPlanResult(
        plan=plan,
        mode=mode,
        target_s=float(target_s),
        t_abc_s=best.get("T_abc"),
        bpm=best.get("bpm"),
        bpm_polished=bool(best.get("bpm_polished")),
        abc_valid=bool(best.get("abc_valid")),
        score=float(best[score_key]),
        diagnostics=best_diag,
        candidates=candidates,
    )


def generate_semantic_t4(
    pipe,
    plan,
    *,
    t_abc_s: float | None = None,
    target_s: float | None = None,
    flex: bool = False,
    sampling=None,
    cancelled=None,
    on_token=None,
):
    """Run Stage-2 semantic AR bounded by the product-anchored T4 frame window."""
    import torch
    from .cuda_graph import GraphAR
    from .pipeline import SemanticResult, SymbolicPlan
    from .protocol import negative_prefix
    from .sampling import distribution

    if not isinstance(plan, SymbolicPlan):
        raise TypeError("Pass the SymbolicPlan returned by plan_with_duration()")
    if pipe.backend == "vllm":
        raise ValueError("T4 semantic decoding requires backend='torch' or 'torch-eager'")
    request = plan.request
    expected = token_prefixes(request, pipe.tokenizer, plan.abc_ids)
    if expected != plan.prefix:
        raise ValueError("Plan prefix disagrees with request/exact ABC IDs")
    if t_abc_s is None:
        if not plan.abc:
            raise ValueError("t_abc_s is required when plan.abc is empty")
        score = parse_abc(plan.abc)
        t_abc_s = float(score.voices["Vocal"].time * 60 / score.bpm)
    sampling = resolve_sampling(sampling, pipe.generation_config.semantic)
    lim_fn = t4_frame_limits_flex if flex else t4_frame_limits
    lo, hi = lim_fn(t_abc_s, target_s=target_s)
    limit = min(hi + 1, CONTEXT - len(plan.prefix))
    if lo > limit:
        raise ValueError(f"T4 window [{lo}, {hi}] exceeds remaining context budget {limit}")

    negative = negative_prefix(request, pipe.tokenizer, plan.abc_ids) if request.guidance != 1.0 else None
    prefixes = [plan.prefix] if negative is None else [plan.prefix, negative]
    model = pipe._load_model()
    device = next(model.parameters()).device
    capture = pipe.backend != "torch-eager" and device.type == "cuda"
    rng_device = device if device.type in {"cpu", "cuda"} else torch.device("cpu")
    generator = torch.Generator(device=rng_device).manual_seed(request.seed)
    history: list[int] = []
    stop_reason: str | None = None
    start = time.perf_counter()
    with torch.inference_mode():
        graph = GraphAR(model, prefixes, limit, capture=capture)
        try:
            logits = graph.prefill()
            for step in range(limit):
                if cancelled is not None and cancelled():
                    raise InterruptedError("Cancelled during T4 semantic generation")
                cond = logits[:1]
                uncond = logits[1:] if negative is not None else None
                combined = cond if request.guidance == 1.0 else uncond + request.guidance * (cond - uncond)
                if step >= hi:
                    stop_reason = "forced_music_end"
                    break
                if step < lo:
                    combined = combined.clone()
                    combined[:, MUSIC_END] = -torch.inf
                filtered = distribution(combined, sampling, history, step, "semantic", legacy_off=request.cot == "off")
                if sampling.temperature == 0:
                    next_id = filtered.argmax(-1, keepdim=True)
                else:
                    probs = filtered.softmax(-1)
                    if device.type == "mps":
                        next_id = torch.multinomial(probs.cpu(), 1, generator=generator).to(device)
                    else:
                        next_id = torch.multinomial(probs, 1, generator=generator)
                token = int(next_id.item())
                if on_token is not None:
                    on_token("semantic", token)
                if token == MUSIC_END:
                    stop_reason = "sampled_music_end"
                    break
                history.append(token)
                if step + 1 < limit:
                    logits = graph.step(token)
        finally:
            graph.close()

    elapsed = time.perf_counter() - start
    truncated = stop_reason is None
    codec_tokens = [int(t) - CODEC_OFFSET for t in history]
    t_audio_est = (1920 * len(history) - 64) / 48000 if history else 0.0
    timing = {"seconds": elapsed, "output_tokens": len(history) + int(not truncated), "t4_end_reason": stop_reason}
    meta = {
        "semantic_frames": len(history),
        "min_frames": lo,
        "max_frames": hi,
        "end_reason": stop_reason or "token_limit",
        "t_abc_s": float(t_abc_s),
        "t_audio_est_s": t_audio_est,
        "screened": bool(stop_reason and lo <= len(history) <= hi),
        "wall_s": elapsed,
    }
    return SemanticResult(plan, codec_tokens, timing, truncated), meta


def generate_song_with_duration(
    pipe,
    style: str,
    lyrics: str,
    target_s: float,
    *,
    mode: str = "base_guard_v9",
    adapter_path: str | Path | None = None,
    num_candidates: int | None = None,
    conditional_bo2: bool | None = None,
    seed: int = 831001,
    cot: str = "full",
    request_id: str = "song",
    t4: bool = True,
    abc_sampling=None,
    semantic_sampling=None,
    cancelled=None,
):
    """End-to-end duration-controlled song generation returning `(SongResult, DurationPlanResult, t4_meta)`."""
    from .pipeline import ARResult
    from .storage import identity

    started = time.perf_counter()
    plan_res = plan_with_duration(
        pipe,
        style,
        lyrics,
        target_s,
        mode=mode,
        adapter_path=adapter_path,
        num_candidates=num_candidates,
        conditional_bo2=conditional_bo2,
        seed=seed,
        cot=cot,
        request_id=request_id,
        abc_sampling=abc_sampling,
    )
    if t4 and plan_res.t_abc_s is not None:
        semantic, t4_meta = generate_semantic_t4(
            pipe,
            plan_res.plan,
            t_abc_s=plan_res.t_abc_s,
            target_s=target_s,
            flex=plan_res.mode in ("base_guard_v9_flex", "r12_guard_v12_flex"),
            sampling=semantic_sampling,
            cancelled=cancelled,
        )
    else:
        semantic = pipe.generate_semantic(plan_res.plan, sampling=semantic_sampling, cancelled=cancelled)
        t4_meta = None
    config = pipe.effective_config(plan_res.plan.request, abc_sampling=abc_sampling, semantic_sampling=semantic_sampling)
    config["duration_control"] = {
        "mode": plan_res.mode,
        "target_s": plan_res.target_s,
        "t_abc_s": plan_res.t_abc_s,
        "bpm_polished": plan_res.bpm_polished,
        "bo2_retried": bool(plan_res.diagnostics.get("bo2_retried", False)),
        "t4": bool(t4 and t4_meta is not None),
    }
    uid = identity({"request": plan_res.plan.request.to_dict(), "config": config, "weights": pipe.weights})
    song = pipe.render_ar(ARResult(semantic, config, uid, started), cancelled=cancelled)
    if t4_meta is not None:
        if t4_meta.get("end_reason") == "forced_music_end":
            song.audio = apply_cosine_fadeout(song.audio, sample_rate=song.sample_rate, fade_s=1.5)
            t4_meta["fadeout_applied"] = True
        else:
            t4_meta["fadeout_applied"] = False
    return song, plan_res, t4_meta
