"""Pure-Python unit tests for Guard-v8 duration control and bundled R10-C checkpoint."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys

import pytest

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from yue2.duration_control import (  # noqa: E402
    GuardV8,
    aesthetic_bo_score_v10,
    build_guard_vocab,
    default_r10c_adapter,
    describe_abc,
    duration_prompt_ids,
    parse_abc,
    parse_lora_tensor_key,
    polish_bpm,
    t4_frame_limits,
)
from yue2.protocol import ABC_START, EOD, SongRequest, token_prefixes  # noqa: E402


class _MockTokenizer:
    """Tiny deterministic tokenizer implementing the surface used by GuardV8 & prompt IDs."""

    def __init__(self, extra_tokens=()):
        base = [
            "<pad>",
            " ",
            "M",
            "M:4/4",
            "K",
            "K:G",
            "-",
            "intro",
            "Intro",
            "interlude",
            "instrumental",
            "outro",
            "Outro",
            "silence",
            "verse",
            "chorus",
            "pre",
            "bridge",
            "%",
            "\n",
        ]
        self.tokens = list(dict.fromkeys([*base, *extra_tokens]))
        self.tok2id = {t: i for i, t in enumerate(self.tokens)}
        self.vocab_size = len(self.tokens)

    def encode(self, text):
        if text in self.tok2id:
            return [self.tok2id[text]]
        ids = []
        for ch in text:
            if ch not in self.tok2id:
                self.tok2id[ch] = len(self.tokens)
                self.tokens.append(ch)
                self.vocab_size = len(self.tokens)
            ids.append(self.tok2id[ch])
        return ids

    def decode(self, ids):
        return "".join(self.tokens[i] for i in ids)


def _sample_abc(bpm: int = 120) -> str:
    return (
        "X:1\n"
        "T:\n"
        "M:4/4\n"
        "L:1/4\n"
        f"Q:1/4={bpm}\n"
        'V: Vocal clef=treble name="Vocal Melody" snm="Vocal"\n'
        'V: Ins clef=treble name="Ins Melody" snm="Inst."\n'
        "K:C\n"
        "% verse\n"
        "V: Vocal\n"
        '"C"C4|"G"D4|\n'
        "V: Ins\n"
        "C4|G4|\n"
        "% outro\n"
        "V: Vocal\n"
        "C4|Z|\n"
        "V: Ins\n"
        "C4|Z|\n"
    )


def _feed_header(guard: GuardV8, meter: str | None = "4/4", bpm: int = 120):
    guard.feed("X:1\n")
    guard.feed("T:\n")
    if meter is not None:
        guard.feed(f"M:{meter}\n")
    for line in (
        "L:1/4\n",
        f"Q:1/4={bpm}\n",
        'V: Vocal clef=treble name="Vocal Melody" snm="Vocal"\n',
        'V: Ins clef=treble name="Ins Melody" snm="Inst."\n',
        "K:C\n",
    ):
        guard.feed(line)


def test_parse_abc_and_polish_bpm():
    abc = _sample_abc(bpm=120)
    score = parse_abc(abc)
    assert score.bpm == 120
    # 4 bars of 4/4 = 16 quarter notes at 120 BPM = 8.0 seconds.
    desc = describe_abc(abc)
    assert desc["abc_valid"] is True
    assert desc["T_abc"] == pytest.approx(8.0)
    assert desc["seen_outro"] is True
    assert desc["meter"] == "4/4"

    # Target 7.8s => speed up within +5% (123 BPM -> ~7.805s)
    new_abc, new_bpm, new_t, changed = polish_bpm(abc, target_s=7.8)
    assert changed is True
    assert 114 <= new_bpm <= 126
    assert abs(new_t - 7.8) < abs(8.0 - 7.8)
    assert parse_abc(new_abc).bpm == new_bpm


def test_t4_frame_limits():
    for t in (45.0, 75.0, 150.0, 270.0):
        lo, hi = t4_frame_limits(t)
        margin = min(6.0, 0.05 * t)
        assert lo < hi
        assert abs(((1920 * lo - 64) / 48000) - (t - margin)) <= 0.041
        assert abs(((1920 * hi - 64) / 48000) - (t + margin)) <= 0.041


def test_guard_v8_header_meter_lock():
    g = GuardV8(75, mode="lora_guard_v8", lyrics="[Verse]\nhello world", style="English, Pop, 92 BPM, 4/4")
    assert g.feed("X:1\n") == ""
    assert g.feed("T:\n") == "M:4/4\n"
    assert g.meter_locked is True
    assert g.header == ["X:1", "T:", "M:4/4"]

    g34 = GuardV8(90, mode="base_guard_v8", lyrics="[Verse]\nhello", style="English, Folk, 84 BPM, 3/4")
    assert g34.feed("X:1\n") == ""
    assert g34.feed("T:\n") == "M:3/4\n"
    assert g34.meter_locked is True

    g_none = GuardV8(75, mode="base_guard_v8", lyrics="[Verse]\nhello", style="English, Pop, 92 BPM")
    assert g_none.feed("X:1\n") == ""
    assert g_none.feed("T:\n") == ""
    assert g_none.meter_locked is False


def test_guard_v8_lyric_aware_outro_delay():
    # 20 Chinese characters => target_syllables=20, 88% threshold=17.6
    lyrics = "[Verse]\n一二三四五六七八九十\n一二三四五六七八九十"
    g = GuardV8(60, mode="base_guard_v8", lyrics=lyrics, style="Mandarin, Pop, 120 BPM, 4/4")
    _feed_header(g, meter=None, bpm=120)
    assert g.Q_total == 120
    g.feed("% verse\n")
    for i in range(6):
        g.feed("V: Vocal\n")
        g.feed("C4|Z3|\n" if i == 0 else "Z4|\n")
        g.feed("V: Ins\n")
        g.feed("C4|Z3|\n")
    # 24 bars = 96q -> R=24q. Add 3 bars => 27 bars = 108q -> R=12q with only 1 vocal note.
    g.feed("V: Vocal\n")
    g.feed("Z3|\n")
    g.feed("V: Ins\n")
    assert g.feed("Z3|\n") == ""
    assert g.outro_delays >= 1
    assert g.seen_outro is False
    assert g.force_end() is False

    # Add 1 more bar => 28 bars = 112q -> R=8q -> injects % outro now.
    g.feed("V: Vocal\n")
    g.feed("Z|\n")
    g.feed("V: Ins\n")
    assert g.feed("Z|\n") == "% outro\n"
    assert g.seen_outro is True

    # force_end threshold is R<=2 when lyrics incomplete, R<=4 when complete.
    g.feed("V: Vocal\n")
    g.feed("Z|\n")
    g.feed("V: Ins\n")
    g.feed("Z|\n")
    assert g.R == 4
    assert g.force_end() is False
    g.emitted_vocal_notes = 18
    assert g.lyrics_mostly_done() is True
    assert g.force_end() is True


def test_guard_v8_bans_midsong_key_meter_intro_consec_interlude():
    tok = _MockTokenizer()
    vocab = build_guard_vocab(tok)
    lyrics = "[Verse]\nhello world\n[Chorus]\nsing along"

    # Duration-control mode bans both K: and M: mid-song.
    g = GuardV8(75, mode="lora_guard_v8", lyrics=lyrics, style="English, Pop, 120 BPM, 4/4")
    _feed_header(g, meter=None, bpm=120)
    g.feed("% verse\n")
    g.feed("V: Vocal\n")
    banned_mid = set(g.bans(vocab))
    assert set(vocab["key_change"]).issubset(banned_mid)
    assert set(vocab["meter"]).issubset(banned_mid)

    # After seen_section=True at "%", bans intro, silence, early outro, and forbidden bridge.
    g.feed("C4|\n")
    g.feed("V: Ins\n")
    g.feed("C4|\n")
    g.feed("%")
    banned_sec = set(g.bans(vocab))
    assert set(vocab["intro"]).issubset(banned_sec)
    assert set(vocab["silence"]).issubset(banned_sec)
    assert set(vocab["outro"]).issubset(banned_sec)
    assert set(vocab["bridge"]).issubset(banned_sec)

    # Inside % interlude, consecutive interlude/instrumental tokens are banned.
    g.feed(" interlude\n")
    g.feed("%")
    assert set(vocab["interlude"]).issubset(set(g.bans(vocab)))

    # nat_clean still bans mid-song K: key changes.
    gn = GuardV8(75, mode="nat_clean", lyrics=lyrics, style="English, Pop, 120 BPM")
    _feed_header(gn, meter="4/4", bpm=120)
    gn.feed("% verse\n")
    gn.feed("V: Vocal\n")
    assert set(vocab["key_change"]).issubset(set(gn.bans(vocab)))


def test_guard_v8_intro_cap_and_sung_rest_redirect():
    g = GuardV8(45, mode="base_guard_v8", lyrics="[Verse]\nla la la la\n[Chorus]\nhey hey", style="English, Pop, 120 BPM, 4/4")
    _feed_header(g, meter=None, bpm=120)
    g.feed("% intro\n")
    g.feed("V: Vocal\n")
    g.feed("Z2|\n")
    g.feed("V: Ins\n")
    assert g.feed("Z2|\n") == "% verse\n"
    assert g.intro_redirects == 1
    assert g.current_section == "verse"

    # 3 consecutive sung rest bars inside verse -> redirects to % interlude.
    g.feed("V: Vocal\n")
    g.feed("Z3|\n")
    g.feed("V: Ins\n")
    assert g.feed("Z3|\n") == "% interlude\n"
    assert g.interlude_redirects == 1
    assert g.interlude_count == 1

    # Max redirects for <=90s is 1, so another 3 rest bars inside chorus does not redirect again.
    g.feed("% chorus\n")
    g.feed("V: Vocal\n")
    g.feed("Z3|\n")
    g.feed("V: Ins\n")
    assert g.feed("Z3|\n") == ""
    assert g.interlude_redirects == 1


def test_aesthetic_bo_score_v10():
    style = "Mandarin, Pop, 92 BPM, 4/4"
    lyrics = "[Verse]\n" + "一二三四五六七八九十\n" * 9
    good = {
        "abc_valid": True,
        "truncated": False,
        "T_abc": 75.0,
        "seen_outro": True,
        "stripped_abc": "M:4/4\nQ:1/4=92\n% verse\n% outro\n",
        "motif_repetition": 0.35,
        "vocal_sung_pct": 0.80,
        "max_consec_sung_rest": 1,
        "note_syl_ratio": 1.00,
        "mean_base_nll": 0.30,
        "end_reason": "sampled_abc_end",
        "outro_source": "natural",
    }
    base = aesthetic_bo_score_v10(75, style, lyrics, good)
    assert base < aesthetic_bo_score_v10(75, style, lyrics, dict(good, note_syl_ratio=0.68))
    assert base < aesthetic_bo_score_v10(75, style, lyrics, dict(good, stripped_abc="M:4/4\nQ:1/4=184\n% verse\n% outro\n"))
    assert base < aesthetic_bo_score_v10(75, style, lyrics, dict(good, stripped_abc="M:3/4\nQ:1/4=92\n% verse\n% outro\n"))
    assert base < aesthetic_bo_score_v10(75, style, lyrics, dict(good, stripped_abc="M:4/4\nQ:1/4=92\n% verse\n% intro\n% outro\n"))
    assert base < aesthetic_bo_score_v10(75, style, lyrics, dict(good, stripped_abc="M:4/4\nQ:1/4=92\n% verse\n% interlude\n% interlude\n% outro\n"))
    assert aesthetic_bo_score_v10(75, style, lyrics, dict(good, abc_valid=False)) == 1e6


def test_duration_prompt_ids():
    tok = _MockTokenizer()
    style = "English, Pop, 110 BPM, 4/4"
    lyrics = "[Verse]\nhello"
    native_ids = duration_prompt_ids(style, lyrics, tok, target_s=None)
    assert native_ids == token_prefixes(SongRequest(style=style, lyrics=lyrics), tok)

    dur_ids = duration_prompt_ids(style, lyrics, tok, target_s=75)
    assert dur_ids[0] == EOD
    assert dur_ids[-1] == ABC_START
    text = tok.decode(dur_ids[1:-1])
    assert "[Duration]\n75s\n[Tags]\n" in text
    assert text != tok.decode(native_ids[1:-1])


def test_parse_lora_tensor_key_and_bundled_r10c_checkpoint():
    mod, which = parse_lora_tensor_key(
        "base_model.model.model.layers.12.self_attn.q_proj.lora_A.weight"
    )
    assert mod == "model.layers.12.self_attn.q_proj"
    assert which == "A"
    with pytest.raises(ValueError):
        parse_lora_tensor_key("model.layers.12.mlp.gate_proj.weight")

    ckpt = default_r10c_adapter()
    sf_path = ckpt / "adapter_model.safetensors"
    cfg_path = ckpt / "adapter_config.json"
    raw = sf_path.read_bytes()
    assert len(raw) == 3687000
    assert hashlib.sha256(raw).hexdigest() == "d00651693bd86784260a444665f501dc24ef4113d134ed9c7bb0445e7287599b"

    header_len = struct.unpack("<Q", raw[:8])[0]
    header = json.loads(raw[8:8 + header_len].decode("utf-8"))
    keys = [k for k in header if k != "__metadata__"]
    assert len(keys) == 128

    seen_layers = set()
    seen_projs = set()
    for key in keys:
        assert header[key]["dtype"] == "BF16"
        mod_path, kind = parse_lora_tensor_key(key)
        assert kind in ("A", "B")
        assert ".mlp." not in mod_path
        parts = mod_path.split(".")
        assert parts[:2] == ["model", "layers"]
        layer_idx = int(parts[2])
        assert 12 <= layer_idx <= 27
        assert parts[3] == "self_attn"
        seen_layers.add(layer_idx)
        seen_projs.add(parts[4])

    assert seen_layers == set(range(12, 28))
    assert seen_projs == {"q_proj", "k_proj", "v_proj", "o_proj"}

    cfg_text = cfg_path.read_text(encoding="utf-8")
    assert "/workspace" not in cfg_text
    cfg = json.loads(cfg_text)
    assert cfg["base_model_name_or_path"] == "m-a-p/YuE2-3B"
    assert cfg["r"] == 8
    assert cfg["lora_alpha"] == 16


def test_cli_help():
    cli = REPO / "experiments/duration_control/run_duration_control.py"
    proc = subprocess.run([sys.executable, str(cli), "--help"], capture_output=True, text=True, check=False)
    assert proc.returncode == 0
    for flag in ("--mode", "--target-s", "--adapter", "--candidates", "--plan-only"):
        assert flag in proc.stdout
