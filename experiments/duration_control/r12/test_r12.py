"""Pure-Python unit tests for R12 Guard-v12, Guard-v12-Flex, stripping, anti-loop ASR, and winner ranking."""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import r12_common  # noqa: E402,F401
from r12_common import (  # noqa: E402
    R12_ANY_CUE_RE,
    aesthetic_bo_score_r12,
    clean_hallucinations_anti_loop,
    format_closing_cue_r12,
    strip_r12_text_only,
    vocal_motif_loops,
)
from r12_guard import GuardV12, GuardV12Flex  # noqa: E402
from r12_pipeline import rank_r12_winners  # noqa: E402


HEADER_LINES = [
    "X:1",
    "T:Test Song",
    "M:4/4",
    "L:1/8",
    "Q:1/4=120",
    "P:A",
    "V:Vocal",
    "K:C",
]


def _feed_lines(g: GuardV12, lines: list[str]) -> list[str]:
    forced_all = []
    for ln in lines:
        f = g.feed(ln + "\n")
        if f:
            forced_all.append(f)
    return forced_all


def _bar_pair(vocal: str = "C2 D2 E2 F2 | G2 A2 G2 F2 | E2 D2 C2 D2 | E2 F2 G2 C2 |",
              ins: str = '"C" C2 G2 | "F" F2 C2 | "G" G2 D2 | "C" C4 |') -> list[str]:
    return ["V: Vocal", vocal, "V: Ins", ins]


def test_r12_clock_only_emits_end_cue_and_passive():
    g = GuardV12(16.0, mode="r12_clock_only", lyrics="[Verse]\nHello world\n", style="120 BPM Pop")
    assert g.passive_clock is True
    assert g.r12_closing_syntax is True
    assert g.duration_control is False
    assert g.guarded is True
    assert format_closing_cue_r12(7.6) == "% [end=8s]\n"

    _feed_lines(g, HEADER_LINES)
    # Feed inline section cue trigger as raw "%" token
    sec_cue = g.feed("%")
    assert sec_cue == " [left=16s]", f"unexpected section cue: {sec_cue!r}"
    g.feed(" verse\n")

    # 4 bars at 120 BPM = 16q = 8s -> remaining_s = 8s -> triggers % [end=8s]\n
    forced = _feed_lines(g, _bar_pair())
    assert forced == ["% [end=8s]\n"], f"expected closing cue, got {forced}"
    assert g._after_closing_cue is True
    assert g.outro_source is None  # passive clock never injects outro
    assert g.meter_locked is False  # passive clock never locks meter
    # Next piece clears _after_closing_cue
    g.feed("V")
    assert g._after_closing_cue is False


def test_r12_guard_v12_fixes_inherited():
    # 1. [Verse]-only lyrics keep chorus unbanned
    g = GuardV12(105.0, mode="r12_guard_v12", lyrics="[Verse]\nLine 1\n[Verse]\nLine 2\n", style="120 BPM Pop")
    assert "chorus" not in g.forbidden
    assert g.passive_clock is False
    assert g.duration_control is True
    assert g.r12_closing_syntax is True

    # 2. Seconds-capped earliest_end_q on slow BPM (60 BPM, 240s -> cap <= 10s = 10q)
    g_slow = GuardV12(240.0, mode="r12_guard_v12", lyrics="[Verse]\nA\n[Chorus]\nB\n", style="60 BPM Ballad")
    _feed_lines(g_slow, [x.replace("120", "60") for x in HEADER_LINES])
    assert g_slow.earliest_end_q <= 10, f"expected <=10q cap at 60 BPM, got {g_slow.earliest_end_q}"

    # 3. consec_repeat_blocks >= 3 breaks runaway loop inside extended window even if lyrics incomplete
    g_rep = GuardV12(40.0, mode="r12_guard_v12", lyrics="[Verse]\n" + "word " * 200, style="120 BPM Pop")
    _feed_lines(g_rep, HEADER_LINES)
    g_rep.feed("%")
    g_rep.feed(" verse\n")
    # 120 BPM: 40s = 80q. Three 4-bar blocks = 48q, leaving R = 32q <= max(48, 3*soft_margin_q).
    f1 = _feed_lines(g_rep, _bar_pair())
    f2 = _feed_lines(g_rep, _bar_pair())
    f3 = _feed_lines(g_rep, _bar_pair())
    assert not any("outro" in x for x in f1 + f2)
    assert any("outro" in x for x in f3), f"expected repb>=3 outro, got {f3}"
    assert g_rep.repeat_outro_triggers == 1


def test_guard_v12_flex_delays_outro_and_emits_closing_cue():
    # R11-E mode in Flex emits % [left=XXs]\n
    g11 = GuardV12Flex(60.0, mode="r11_guard_v9", lyrics="[Verse]\n" + "word " * 200, style="120 BPM Pop")
    assert g11.r12_closing_syntax is False
    _feed_lines(g11, HEADER_LINES)
    g11.feed("%")
    g11.feed(" verse\n")
    # 60s at 120 BPM = 120q; tol_s = 3.0s -> delay until remaining_s <= -1.5s (-3q)
    # Feed 7 distinct 4-bar blocks = 112q (rem=4s) -> should NOT inject outro yet (only closing cue)
    forced_all = []
    for k in range(7):
        forced_all.extend(_feed_lines(g11, _bar_pair(vocal=f"C2 D2 E2 F2 | G2 A2 G2 F2 | E2 D2 C2 D2 | E2 F2 G2 C{k % 2 + 1} |")))
    assert not any("outro" in x for x in forced_all), f"should delay outro when lyrics incomplete: {forced_all}"
    assert any(x.startswith("% [left=") for x in forced_all), f"expected R11 closing cue in Flex: {forced_all}"

    # R12 mode in Flex emits % [end=XXs]\n and honors repb>=3 breaker
    g12 = GuardV12Flex(60.0, mode="r12_guard_v12", lyrics="[Verse]\n" + "word " * 200, style="120 BPM Pop")
    assert g12.r12_closing_syntax is True
    _feed_lines(g12, HEADER_LINES)
    g12.feed("%")
    g12.feed(" verse\n")
    forced_r12 = []
    for k in range(7):
        forced_r12.extend(_feed_lines(g12, _bar_pair(vocal=f"C2 D2 E2 F2 | G2 A2 G2 F2 | E2 D2 C2 D2 | E2 F2 G2 C{k % 2 + 1} |")))
    assert any(x.startswith("% [end=") for x in forced_r12), f"expected R12 closing cue in Flex: {forced_r12}"
    assert g12.outro_source is None
    # One more 4-bar block pushes rem = -4s <= -1.5s -> commits outro
    f_end = _feed_lines(g12, _bar_pair(vocal="C2 D2 E2 F2 | G2 A2 G2 F2 | E2 D2 C2 D2 | E2 F2 G2 D2 |"))
    assert any("outro" in x for x in f_end), f"expected outro past -0.5*tol_s, got {f_end}"


def test_strip_and_cue_regex():
    raw = (
        "X:1\nT:A\nM:4/4\nL:1/8\nQ:1/4=120\nP:A\nV:Vocal\nK:C\n"
        "% [left=45s] verse\nV: Vocal\nC4|\nV: Ins\nC4|\n"
        "% [end=8s]\n% [left=8s] outro\nV: Vocal\nZ|\nV: Ins\nC4|\n% [end=0s]\n"
    )
    clean = strip_r12_text_only(raw)
    assert "% verse\n" in clean
    assert "% outro\n" in clean
    assert "[left=" not in clean and "[end=" not in clean
    assert not R12_ANY_CUE_RE.search(clean)
    assert R12_ANY_CUE_RE.search("% [end=4s]\n")
    assert R12_ANY_CUE_RE.search("% [left=10s] verse\n")


def test_clean_hallucinations_anti_loop():
    zh_loop = "我们一起唱 作词 李宗盛 作曲 李宗盛 编曲 张三 耶耶耶耶耶耶耶耶耶 明天更好"
    cleaned = clean_hallucinations_anti_loop(zh_loop)
    assert "李宗盛" not in cleaned
    assert "编曲" not in cleaned
    assert "耶耶耶耶耶耶" not in cleaned
    assert "我们一起唱" in cleaned and "明天更好" in cleaned

    normal_en = "Standing in the rain tonight, singing loud into the sky"
    assert clean_hallucinations_anti_loop(normal_en) == normal_en


def test_rank_r12_winners():
    summaries = {
        "R12-A": {
            "status": "ok", "best_epoch": "epoch4", "t1_valid": 24, "t1_MAE_s": 12.0, "t1_slope": 0.9,
            "product": {"effective_pass_rate": 0.75, "natural_end_rate": 0.92, "lyric_complete_rate": 0.83, "no_excess_repeat_rate": 0.92},
        },
        "R12-B": {
            "status": "ok", "best_epoch": "epoch3", "t1_valid": 23, "t1_MAE_s": 15.0, "t1_slope": 0.8,
            "product": {"effective_pass_rate": 0.83, "natural_end_rate": 0.92, "lyric_complete_rate": 0.92, "no_excess_repeat_rate": 0.92},
        },
        "R12-C": {
            "status": "ok", "best_epoch": "epoch5", "t1_valid": 18, "t1_MAE_s": 28.0, "t1_slope": 0.4,
            "product": {"effective_pass_rate": 0.58, "natural_end_rate": 0.75, "lyric_complete_rate": 0.75, "no_excess_repeat_rate": 0.83},
        },
        "R12-D": {
            "status": "ok", "best_epoch": "epoch2", "t1_valid": 24, "t1_MAE_s": 14.0, "t1_slope": 0.95,
            "product": {"effective_pass_rate": 0.75, "natural_end_rate": 0.92, "lyric_complete_rate": 0.83, "no_excess_repeat_rate": 0.92},
        },
    }
    top2 = rank_r12_winners(summaries, top_k=2)
    assert top2 == [("R12-B", "epoch3"), ("R12-A", "epoch4")], f"unexpected top2: {top2}"


def test_vocal_motif_loops_and_149073_45_regression():
    # Reproduces 149073-45 R11-E chord-transposed robotic melody loop (nsr=1.617)
    looped_abc = (
        "X:1\nT:\nM:4/4\nL:1/16\nQ:1/4=128\nV: Vocal\nV: Ins\nK:C\n"
        "% chorus\n"
        "V: Vocal\n"
        '"C"c4d4e4g4|"C"a4g4e4d4|"Am"c4d4e4g4|"Am"a4g4e4d4|\n'
        "V: Ins\nZ4|\n"
        "V: Vocal\n"
        '"F"c4d4e4g4|"F"a4g4e4d2c2|"G"d16|"G"z8c2d2e2g2|\n'
        "V: Ins\nZ4|\n"
        "% outro\nV: Vocal\nZ2|\nV: Ins\nZ2|\n"
    )
    clean_abc = (
        "X:1\nT:\nM:4/4\nL:1/16\nQ:1/4=129\nV: Vocal\nV: Ins\nK:C\n"
        "% chorus\n"
        "V: Vocal\n"
        'z8e4g4|"C"c\'2g2g2e2e2d2d2c2|"C"d2e4z6e2g2|"Am7"a3a3a2a4z4|\n'
        "V: Ins\nZ4|\n"
        "% outro\nV: Vocal\nZ2|\nV: Ins\nZ2|\n"
    )
    m1_l, m2_l = vocal_motif_loops(looped_abc)
    m1_c, m2_c = vocal_motif_loops(clean_abc)
    assert m2_l >= 2, f"expected chord-stripped 2-bar loop >=2, got {(m1_l, m2_l)}"
    assert m1_c < 3 and m2_c < 2, f"unexpected loop on clean melody: {(m1_c, m2_c)}"

    prompt = {"target_s": 45.0, "style": "Mandarin, Pop, 63 BPM, 4/4", "lyrics": "[Chorus]\n我还爱你\n"}
    row_loop = {
        "abc_valid": True, "truncated": False, "T_abc": 45.0, "stripped_abc": looped_abc,
        "end_reason": "sampled_abc_end", "outro_source": "injected",
        "note_syl_ratio": 1.617, "motif_repetition": 0.125, "vocal_sung_pct": 0.7,
        "max_consec_sung_rest": 1, "mean_base_nll": 0.3,
        "vocal_motif_1bar_max": m1_l, "vocal_motif_2bar_max": m2_l,
    }
    row_clean = {
        **row_loop, "stripped_abc": clean_abc, "note_syl_ratio": 0.979,
        "vocal_motif_1bar_max": m1_c, "vocal_motif_2bar_max": m2_c,
    }
    s_loop = aesthetic_bo_score_r12(prompt, row_loop, flex=True)
    s_clean = aesthetic_bo_score_r12(prompt, row_clean, flex=True)
    assert s_loop - s_clean >= 15.0, f"expected strong penalty for surplus-note loop: loop={s_loop}, clean={s_clean}"

