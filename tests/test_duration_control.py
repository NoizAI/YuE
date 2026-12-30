"""Pure-Python unit tests for Guard-v9 duration control and bundled R10-C checkpoint."""
from __future__ import annotations

import hashlib
import json
import math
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
    GuardV9,
    GuardV9Flex,
    GuardV12,
    GuardV12Flex,
    aesthetic_bo_score_flex,
    aesthetic_bo_score_v10,
    aesthetic_bo_score_v11,
    aesthetic_bo_score_v12,
    apply_cosine_fadeout,
    build_guard_vocab,
    default_r10c_adapter,
    default_r12c_adapter,
    default_r12d_adapter,
    describe_abc,
    duration_prompt_ids,
    flex_tol_s,
    needs_bo2_retry,
    parse_abc,
    parse_lora_tensor_key,
    polish_bpm,
    polish_bpm_flex,
    resolve_adapter_dir,
    t4_frame_limits,
    t4_frame_limits_flex,
    t4_frame_limits_v11,
    vocal_motif_loops,
)
from yue2.protocol import ABC_START, EOD, SongRequest, token_prefixes  # noqa: E402


class _MockTokenizer:
    """Tiny deterministic tokenizer implementing the surface used by GuardV9 & prompt IDs."""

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
            "% verse",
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


def _feed_header(guard: GuardV9, meter: str | None = "4/4", bpm: int = 120):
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


def _feed_pair(guard: GuardV9, vocal_line: str, ins_line: str) -> str:
    guard.feed("V: Vocal\n")
    guard.feed(vocal_line + "\n")
    guard.feed("V: Ins\n")
    return guard.feed(ins_line + "\n")


def test_parse_abc_and_polish_bpm():
    abc = _sample_abc(bpm=120)
    score = parse_abc(abc)
    assert score.bpm == 120
    desc = describe_abc(abc)
    assert desc["abc_valid"] is True
    assert desc["T_abc"] == pytest.approx(8.0)
    assert desc["seen_outro"] is True
    assert desc["meter"] == "4/4"

    new_abc, new_bpm, new_t, changed = polish_bpm(abc, target_s=7.8)
    assert changed is True
    assert 114 <= new_bpm <= 126
    assert abs(new_t - 7.8) < abs(8.0 - 7.8)
    assert parse_abc(new_abc).bpm == new_bpm


def test_t4_frame_limits_and_product_anchor():
    assert t4_frame_limits_v11 is t4_frame_limits
    for t in (45.0, 75.0, 150.0, 270.0):
        lo, hi = t4_frame_limits(t)
        lo_s = (1920 * lo - 64) / 48000
        hi_s = (1920 * hi - 64) / 48000
        assert lo < hi
        assert abs(lo_s - (t - min(6.0, 0.05 * t))) <= 0.041
        assert abs(hi_s - (t + min(8.0, 0.06 * t))) <= 0.041

    # Drifted T_abc=156s with target_s=150s must be anchored down near target+tol (159s)
    lo_a, hi_a = t4_frame_limits(156.0, target_s=150.0)
    hi_a_s = (1920 * hi_a - 64) / 48000
    assert hi_a_s <= 159.05
    assert lo_a < hi_a


def test_apply_cosine_fadeout_pure_python():
    samples = [[1.0, -1.0] for _ in range(100)]
    faded = apply_cosine_fadeout(samples, sample_rate=10, fade_s=2.0)  # 20 samples
    assert faded[0] == [1.0, -1.0]
    assert faded[79] == [1.0, -1.0]
    assert faded[80][0] == pytest.approx(1.0)
    assert faded[90][0] == pytest.approx(0.5, abs=0.1)
    assert abs(faded[-1][0]) < 1e-6
    assert abs(faded[-1][1]) < 1e-6
    # Original list untouched
    assert samples[-1] == [1.0, -1.0]


def test_guard_v9_aliases_header_meter_lock_and_open_tie():
    assert GuardV8 is GuardV9
    g = GuardV9(75, mode="lora_guard_v8", lyrics="[Verse]\nhello world", style="English, Pop, 92 BPM, 4/4")
    assert g.mode == "lora_guard_v9"
    assert g.feed("X:1\n") == ""
    assert g.feed("T:\n") == "M:4/4\n"
    assert g.meter_locked is True
    assert g.header == ["X:1", "T:", "M:4/4"]

    gb = GuardV9(90, mode="base_guard_v8", lyrics="[Verse]\nhello", style="English, Folk, 84 BPM, 3/4")
    assert gb.mode == "base_guard_v9"
    assert gb.feed("X:1\n") == ""
    assert gb.feed("T:\n") == "M:3/4\n"
    assert gb.meter_locked is True
    # Completing header must NOT set open_tie=True
    for line in (
        "L:1/4\n",
        "Q:1/4=84\n",
        'V: Vocal clef=treble name="Vocal Melody" snm="Vocal"\n',
        'V: Ins clef=treble name="Ins Melody" snm="Inst."\n',
        "K:C\n",
    ):
        gb.feed(line)
    assert gb.open_tie is False
    assert gb.ins == 0


def test_guard_v9_terminal_outro_lock_and_tail_persistence():
    tok = _MockTokenizer()
    vocab = build_guard_vocab(tok)
    lyrics = "[Verse]\nhello world\n[Chorus]\nsing along"
    g = GuardV9(60, mode="base_guard_v9", lyrics=lyrics, style="English, Pop, 120 BPM, 4/4")
    _feed_header(g, meter=None, bpm=120)
    g.feed("% verse\n")
    _feed_pair(g, "C4|D4|", "C4|D4|")
    g.feed("% outro\n")
    assert g.seen_outro is True

    # At fresh line boundary, ALL percent-starting tokens are banned.
    assert set(vocab["percent_all"]).issubset(set(g.bans(vocab)))

    # Even inside the final 128-token safety tail, terminal outro lock AND K: ban persist!
    assert g.mask_end(step=1900, limit=2000) is False
    tail_bans = set(g.bans(vocab))
    assert set(vocab["percent_all"]).issubset(tail_bans)
    g.feed("V: Vocal\n")
    tail_vocal_bans = set(g.bans(vocab))
    assert set(vocab["key_change"]).issubset(tail_vocal_bans)


def test_guard_v9_guaranteed_outro_no_jump_skip_and_soft_landing():
    # 20 Chinese characters -> target_syllables=20, 88% threshold=17.6
    lyrics = "[Verse]\n一二三四五六七八九十\n一二三四五六七八九十"
    g = GuardV9(60, mode="base_guard_v9", lyrics=lyrics, style="Mandarin, Pop, 120 BPM, 4/4")
    _feed_header(g, meter=None, bpm=120)
    assert g.Q_total == 120
    g.feed("% verse\n")
    # Jump straight to 28 bars = 112q (R=8q) with only 1 vocal note emitted:
    # MUST STILL inject % outro (no jump-window skip!). Use distinct Ins bars so
    # the runaway-repeat breaker doesn't fire first.
    for i in range(7):
        ins_bar = f"{'CDEFGAB'[i]}4|Z3|"
        out = _feed_pair(g, "C4|Z3|" if i == 0 else "Z4|", ins_bar)
    assert out == "% outro\n"
    assert g.seen_outro is True
    assert g.outro_source == "injected"

    # After 1 bar of outro: section_bars < 2 => EOS not yet eligible.
    _feed_pair(g, "Z|", "Z|")
    assert g.R == 4
    assert g.mask_end(step=100, limit=2000) is True
    assert g.force_end() is False

    # After 2 bars of outro (R=0q <= earliest_end_q): EOS IS eligible, force_end STILL waits for -soft_margin_q!
    _feed_pair(g, "Z|", "Z|")
    assert g.R == 0
    assert g.mask_end(step=100, limit=2000) is False
    assert g.force_end() is False

    # Past -soft_margin_q (-8q): delayed force_end fires.
    _feed_pair(g, "Z2|", "Z2|")
    assert g.R == -8
    assert g.force_end() is True


def test_guard_v9_tight_lyric_interlude_gating_and_monotonic_cursor():
    tok = _MockTokenizer()
    vocab = build_guard_vocab(tok)
    # 100 chars in 45s -> density 2.22 syl/s (>1.25 tight!)
    lyrics = "[Verse]\n" + "一二三四五六七八九十" * 5 + "\n[Chorus]\n" + "一二三四五六七八九十" * 5
    g = GuardV9(45, mode="base_guard_v9", lyrics=lyrics, style="Mandarin, Pop, 120 BPM, 4/4")
    _feed_header(g, meter=None, bpm=120)
    assert g._is_tight_lyrics() is True
    assert g._max_interludes() == 0
    g.feed("% intro\n")
    assert _feed_pair(g, "Z2|", "Z2|") == "% verse\n"
    assert g.intro_redirects == 1
    assert g.current_section == "verse"

    # At "%", interlude must be banned due to tight lyrics.
    g.feed("%")
    assert set(vocab["interlude"]).issubset(set(g.bans(vocab)))
    g.partial = ""

    # 3 consecutive rest bars in verse -> redirects to chorus (NOT interlude!) via monotonic cursor.
    assert _feed_pair(g, "Z3|", "Z3|") == "% chorus\n"
    assert g.interlude_count == 0
    assert g.current_section == "chorus"


def test_guard_v9_repeat_block_breaker():
    lyrics = "[Verse]\n一二三四"
    g = GuardV9(60, mode="base_guard_v9", lyrics=lyrics, style="Mandarin, Pop, 120 BPM, 4/4")
    _feed_header(g, meter=None, bpm=120)
    g.feed("% verse\n")
    # Advance to R=20q (<= max(36, 2.5*soft_margin_q)=36q) with lyrics done
    for _ in range(6):
        _feed_pair(g, "C4|D4|E4|F4|", "C4|D4|E4|F4|")
    # Two identical blocks in a row while R<=36q triggers outro breaker
    assert g.consec_repeat_blocks >= 2
    assert g.seen_outro is True
    assert g.repeat_outro_triggers >= 1


def test_guard_v9_bans_midsong_key_meter_intro_consec_interlude():
    tok = _MockTokenizer()
    vocab = build_guard_vocab(tok)
    lyrics = "[Verse]\nhello world\n[Chorus]\nsing along"

    g = GuardV9(75, mode="lora_guard_v9", lyrics=lyrics, style="English, Pop, 120 BPM, 4/4")
    _feed_header(g, meter=None, bpm=120)
    g.feed("% verse\n")
    g.feed("V: Vocal\n")
    banned_mid = set(g.bans(vocab))
    assert set(vocab["key_change"]).issubset(banned_mid)
    assert set(vocab["meter"]).issubset(banned_mid)

    g.feed("C4|\n")
    g.feed("V: Ins\n")
    g.feed("C4|\n")
    g.feed("%")
    banned_sec = set(g.bans(vocab))
    assert set(vocab["intro"]).issubset(banned_sec)
    assert set(vocab["silence"]).issubset(banned_sec)
    assert set(vocab["outro"]).issubset(banned_sec)
    assert set(vocab["bridge"]).issubset(banned_sec)

    g.feed(" interlude\n")
    g.feed("%")
    assert set(vocab["interlude"]).issubset(set(g.bans(vocab)))


def test_aesthetic_bo_score_v11_and_needs_bo2_retry():
    style = "Mandarin, Pop, 92 BPM, 4/4"
    lyrics = "[Verse]\n" + "一二三四五六七八九十\n" * 9
    clean_abc = "M:4/4\nQ:1/4=92\n% verse\nV: Vocal\nC4|\n% outro\nV: Vocal\nZ|\n"
    good = {
        "abc_valid": True,
        "truncated": False,
        "T_abc": 75.0,
        "seen_outro": True,
        "stripped_abc": clean_abc,
        "motif_repetition": 0.35,
        "vocal_sung_pct": 0.80,
        "max_consec_sung_rest": 1,
        "note_syl_ratio": 1.00,
        "mean_base_nll": 0.30,
        "end_reason": "sampled_abc_end",
        "outro_source": "natural",
        "sec_after_outro": False,
        "last_bar_has_vocal": False,
        "interlude_count": 0,
        "max_consec_repeat_blocks": 1,
    }
    base = aesthetic_bo_score_v11(75, style, lyrics, good)
    assert base < 1000.0
    # Two-tier duration feasibility gate pushes out-of-window candidates >= 1000
    assert aesthetic_bo_score_v11(75, style, lyrics, dict(good, T_abc=82.0)) >= 1000.0
    # Structural penalties
    restart_abc = clean_abc + "% chorus\nV: Vocal\nC4|\n"
    assert aesthetic_bo_score_v11(75, style, lyrics, dict(good, stripped_abc=restart_abc)) > base + 50.0
    vocal_end_abc = "M:4/4\nQ:1/4=92\n% verse\nV: Vocal\nC4|\n% outro\nV: Vocal\nC4|\n"
    assert aesthetic_bo_score_v11(75, style, lyrics, dict(good, stripped_abc=vocal_end_abc)) > base + 15.0
    assert aesthetic_bo_score_v11(75, style, lyrics, dict(good, end_reason="aligned_abc_end")) > base + 10.0
    assert aesthetic_bo_score_v11(75, style, lyrics, dict(good, abc_valid=False)) == 2e6
    # Legacy v10 scorer still works
    assert math.isfinite(aesthetic_bo_score_v10(75, style, lyrics, good))

    assert needs_bo2_retry(good) is False
    assert needs_bo2_retry(dict(good, end_reason="aligned_abc_end")) is True
    assert needs_bo2_retry(dict(good, sec_after_outro=True)) is True
    assert needs_bo2_retry(dict(good, last_bar_has_vocal=True)) is True
    assert needs_bo2_retry(dict(good, motif_repetition=0.60)) is True
    assert needs_bo2_retry(dict(good, interlude_count=3)) is True
    assert needs_bo2_retry(dict(good, max_consec_repeat_blocks=2)) is True
    assert needs_bo2_retry(dict(good, max_consec_sung_rest=5)) is True
    assert needs_bo2_retry(dict(good, note_syl_ratio=0.75)) is True


def test_guard_v9_verse_only_allows_chorus_and_caps_early_end_and_rep3():
    # Verse-only auto-tagged lyrics (like 94091-105) must NOT ban chorus.
    g = GuardV9(105, mode="base_guard_v9", lyrics="[Verse]\nline1\n[Verse]\nline2", style="Mandarin, Pop, 120 BPM, 4/4")
    assert "chorus" not in g.forbidden
    assert "bridge" in g.forbidden
    assert "pre-chorus" in g.forbidden

    # earliest_end_q capped to <= min(10s, 6%*target_s) in seconds.
    g_slow = GuardV9(210, mode="base_guard_v9", lyrics="[Verse]\nhi\n[Chorus]\nbye", style="Mandarin, Pop, 126 BPM, 4/4")
    _feed_header(g_slow, meter=None, bpm=126)
    assert g_slow.earliest_end_q <= 21

    # Runaway >=3 consecutive identical blocks triggers outro even when lyrics incomplete.
    g_rep = GuardV9(270, mode="base_guard_v9", lyrics="[Verse]\n" + "一二三四五六七八九十\n" * 6, style="Mandarin, Pop, 120 BPM, 4/4")
    _feed_header(g_rep, meter=None, bpm=120)
    g_rep.feed("% verse\n")
    g_rep.elapsed_q = 450
    out = ""
    for _ in range(3):
        out = _feed_pair(g_rep, "C4|D4|E4|F4|", "G4|G4|G4|G4|")
    assert g_rep.consec_repeat_blocks == 3
    assert out == "% outro\n"
    assert g_rep.repeat_outro_triggers == 1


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
    for flag in ("--mode", "--target-s", "--adapter", "--candidates", "--no-conditional-bo2", "--plan-only"):
        assert flag in proc.stdout
    for mode in ("base_guard_v9_flex", "base_guard_v9", "r12_guard_v12_flex", "r12_guard_v12", "lora_guard_v9"):
        assert mode in proc.stdout


def test_flex_tol_deadband_polish_and_t4_flex():
    assert flex_tol_s(45.0) == pytest.approx(2.25)
    assert flex_tol_s(150.0) == pytest.approx(7.5)
    assert flex_tol_s(270.0) == pytest.approx(10.0)

    abc = _sample_abc(bpm=120)  # 8.0s
    _, bpm_same, _, changed_same = polish_bpm_flex(abc, target_s=8.5)
    assert changed_same is False and bpm_same == 120
    _, bpm_new, t_new, changed_new = polish_bpm_flex(abc, target_s=7.0)
    assert changed_new is True and abs(t_new - 7.0) < abs(8.0 - 7.0) and bpm_new >= 120

    lo, hi = t4_frame_limits_flex(150.0, target_s=150.0)
    assert lo < hi


def test_guard_v9_flex_and_v12_clocked_closing_cue():
    tok = _MockTokenizer(extra_tokens=["% verse"])
    vocab = build_guard_vocab(tok)
    g12 = GuardV12(16.0, mode="r12_guard_v12", lyrics="[Verse]\n" + "word " * 80, style="120 BPM Pop")
    assert g12.clocked is True
    _feed_header(g12, meter="4/4", bpm=120)
    assert g12.feed("%") == " [left=16s]"
    g12.feed(" verse\n")
    # 4 bars at 120 BPM = 16q = 8s -> remaining_s=8s -> % [end=8s]\n
    out = _feed_pair(g12, "C4|D4|E4|F4|", "G4|A4|G4|F4|")
    assert out == "% [end=8s]\n"
    assert g12._after_closing_cue is True
    bans = set(g12.bans(vocab))
    assert set(vocab["chorus"]).issubset(bans)
    assert set(vocab["percent_cross"]).issubset(bans)
    g12.feed("V")
    assert g12._after_closing_cue is False

    # Describe cleanly strips both [left=XXs] and [end=XXs]
    raw_abc = _sample_abc(bpm=120).replace("% verse\n", "% [left=8s] verse\n").replace("% outro\n", "% [end=4s]\n% [left=4s] outro\n")
    desc = describe_abc(raw_abc)
    assert desc["abc_valid"] is True
    assert "[left=" not in desc["stripped_abc"] and "[end=" not in desc["stripped_abc"]

    # GuardV12Flex delays outro past remaining_s=4s when lyrics are incomplete
    gf = GuardV12Flex(60.0, mode="r12_guard_v12_flex", lyrics="[Verse]\n" + "word " * 200, style="120 BPM Pop")
    _feed_header(gf, meter="4/4", bpm=120)
    gf.feed("%")
    gf.feed(" verse\n")
    forced = []
    for k in range(7):
        forced.append(_feed_pair(gf, f"C4|D4|E4|{'FG'[k % 2]}4|", f"G4|A4|B4|{'CD'[k % 2]}4|"))
    assert not any("outro" in x for x in forced)
    assert any(x.startswith("% [end=") for x in forced)
    assert gf.outro_source is None
    assert "outro" in _feed_pair(gf, "C4|D4|E4|F4|", "G4|A4|B4|C4|")

    # GuardV9Flex alias instantiates unclocked flex cleanly
    gv9f = GuardV9Flex(60.0, mode="base_guard_v9_flex", lyrics="[Verse]\nhi", style="120 BPM Pop")
    assert gv9f.clocked is False and gv9f.tol_s == pytest.approx(3.0)


def test_vocal_motif_loops_and_score_v12_regression():
    looped = (
        "X:1\nT:\nM:4/4\nL:1/16\nQ:1/4=128\nV: Vocal\nV: Ins\nK:C\n"
        "% chorus\nV: Vocal\n"
        '"C"c4d4e4g4|"C"a4g4e4d4|"Am"c4d4e4g4|"Am"a4g4e4d4|\n'
        "V: Ins\nZ4|\n% outro\nV: Vocal\nZ2|\nV: Ins\nZ2|\n"
    )
    clean = (
        "X:1\nT:\nM:4/4\nL:1/16\nQ:1/4=129\nV: Vocal\nV: Ins\nK:C\n"
        "% chorus\nV: Vocal\n"
        'z8e4g4|"C"c\'2g2g2e2e2d2d2c2|"C"d2e4z6e2g2|"Am7"a3a3a2a4z4|\n'
        "V: Ins\nZ4|\n% outro\nV: Vocal\nZ2|\nV: Ins\nZ2|\n"
    )
    assert vocal_motif_loops(looped)[1] >= 2
    assert vocal_motif_loops(clean) == (1, 1)
    base_row = {
        "abc_valid": True, "truncated": False, "T_abc": 45.0, "end_reason": "sampled_abc_end",
        "outro_source": "injected", "motif_repetition": 0.125, "vocal_sung_pct": 0.7,
        "max_consec_sung_rest": 1, "mean_base_nll": 0.3,
    }
    s_loop = aesthetic_bo_score_v12(45.0, "Mandarin, Pop, 63 BPM, 4/4", "[Chorus]\n我还爱你", {**base_row, "stripped_abc": looped, "note_syl_ratio": 1.617}, flex=True)
    s_clean = aesthetic_bo_score_v12(45.0, "Mandarin, Pop, 63 BPM, 4/4", "[Chorus]\n我还爱你", {**base_row, "stripped_abc": clean, "note_syl_ratio": 0.979}, flex=True)
    assert math.isfinite(aesthetic_bo_score_flex(45.0, "Mandarin, Pop, 63 BPM, 4/4", "[Chorus]\n我还爱你", {**base_row, "stripped_abc": clean, "note_syl_ratio": 0.979}))
    assert s_loop - s_clean >= 15.0


def test_bundled_r12_checkpoints_and_aliases():
    assert resolve_adapter_dir("r12c") == default_r12c_adapter()
    assert resolve_adapter_dir("r12d") == default_r12d_adapter()
    assert resolve_adapter_dir("r10c") == default_r10c_adapter()
    assert resolve_adapter_dir(None, mode="r12_guard_v12_flex") == default_r12d_adapter()
    assert resolve_adapter_dir(None, mode="lora_guard_v9") == default_r10c_adapter()

    specs = [
        (default_r12c_adapter(), 7357184, "d12873402ba05e47d5950a0065aa1b583d27b39c20e79584e168f2780b9cb8b5", 128, 16, 32, set(range(12, 28)), False),
        (default_r12d_adapter(), 12488720, "642620b86ac9bdda267bc9c4b439fd4a302960adc0f5c65f8ce78ab1f6fb3768", 280, 8, 16, set(range(8, 28)), True),
    ]
    for ckpt, exp_size, exp_sha, exp_n, exp_r, exp_a, exp_layers, allow_mlp in specs:
        raw = (ckpt / "adapter_model.safetensors").read_bytes()
        assert len(raw) == exp_size
        assert hashlib.sha256(raw).hexdigest() == exp_sha
        hlen = struct.unpack("<Q", raw[:8])[0]
        header = json.loads(raw[8:8 + hlen].decode("utf-8"))
        keys = [k for k in header if k != "__metadata__"]
        assert len(keys) == exp_n
        layers = set()
        for key in keys:
            assert header[key]["dtype"] == "BF16"
            mod_path, kind = parse_lora_tensor_key(key)
            assert kind in ("A", "B") and "nar_" not in mod_path
            if not allow_mlp:
                assert ".mlp." not in mod_path
            layers.add(int(mod_path.split(".")[2]))
        assert layers == exp_layers
        cfg_text = (ckpt / "adapter_config.json").read_text(encoding="utf-8")
        assert "/workspace" not in cfg_text
        cfg = json.loads(cfg_text)
        assert cfg["base_model_name_or_path"] == "m-a-p/YuE2-3B"
        assert cfg["r"] == exp_r and cfg["lora_alpha"] == exp_a
