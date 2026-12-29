"""Unified BPE annotator for R11 (unclocked R11-A + seconds-cued R11-B/C/D)."""
from __future__ import annotations

import numpy as np

import r11_common  # noqa: F401
from r11_common import R11_ANY_CUE_RE, strip_r11_annotations
from r11_guard import GuardV9
from r4_protocol import piece, prompt_ids, tokenizer
from r7_train_lora import annotate_r7


def annotate_r11(
    row: dict,
    weights: tuple[float, float, float, float],
    replay_ce_weight: float = 0.0,
    clocked: bool = False,
    replay: bool | None = None,
    natural_end_weight: float = 1.0,
    verify: bool = True,
):
    """Exact teacher-forced annotation matching GuardV9 inference token history.

    - `replay=True`: native prompt (no `[Duration]`), vanilla ABC, zero clocks, `kl=1`.
    - `replay=False, clocked=False` (`R11-A`): delegates to `annotate_r7`.
    - `replay=False, clocked=True` (`R11-B/C/D`): injects `% [left=XXs]` section cues +
      standalone `% [left=XXs]\\n` closing cues with `weight=0, kl=0`; weights header `Q:` and
      mid-song section names `type=1`, `outro` section name `type=2`, and terminal `ABC_END`
      `type=3`.
    """
    import duration_planner as dp

    is_rep = bool(row["replay"] if replay is None else replay)
    if not clocked or is_rep:
        ids, w, types, kl = annotate_r7(row, weights, replay_ce_weight, replay=is_rep)
        if not is_rep and natural_end_weight != 1.0:
            w = w * np.float32(natural_end_weight)
        return ids, w, types, kl

    tok = tokenizer()
    native_abc = row["stripped_abc"]
    if R11_ANY_CUE_RE.search(native_abc):
        raise ValueError("expected unannotated native ABC input for R11")
    prefix = prompt_ids(row, tok, True)
    first = len(prefix)
    raw = tok.encode(native_abc)
    tracker = GuardV9(
        float(row["target_s"]),
        mode="r11_clock_only",
        lyrics=row.get("lyrics"),
        style=row.get("style"),
    )

    ids = list(prefix)
    orig_w = [0.0] * first
    types = [0] * first
    kl = [0] * first

    at_line_start = True
    in_q_line = False
    section_kind = 0
    for j, t in enumerate(raw + [dp.ABC_END]):
        is_eos = (t == dp.ABC_END)
        piece_str = "" if is_eos else piece(tok, t)
        if is_eos:
            ids.append(t)
            orig_w.append(1.0)
            types.append(3)
            kl.append(0)
            break

        # Detect header Q: tempo line before appending.
        if at_line_start and not in_q_line and len(tracker.header) < 8:
            st = piece_str.lstrip(" \t")
            if st.startswith("Q:") or (st == "Q" and tok.decode(raw[j:j + 4]).lstrip(" \t").startswith("Q:")):
                in_q_line = True

        # Active section-name span continues until newline.
        if section_kind:
            kind = section_kind
            kl_flag = 0
        elif in_q_line:
            kind = 1
            kl_flag = 0
        else:
            kind = 0
            kl_flag = 1

        ids.append(t)
        orig_w.append(1.0)
        types.append(kind)
        kl.append(kl_flag)

        forced = tracker.feed(piece_str)
        if tracker.error:
            raise ValueError(f"GuardV9 tracker error during annotation: {tracker.error}")
        if forced:
            extra = tok.encode(forced)
            ids.extend(extra)
            orig_w.extend([0.0] * len(extra))
            types.extend([0] * len(extra))
            kl.extend([0] * len(extra))
            if tracker.event == "section_cue":
                # Peek section name right after `%` in native tokens to choose 3x vs 5x outro weight.
                peek = tok.decode(raw[j + 1:min(j + 16, len(raw))])
                line_tail = peek.split("\n", 1)[0].strip().lower()
                section_kind = 2 if line_tail.startswith("outro") else 1

        if "\n" in piece_str:
            at_line_start = piece_str.endswith("\n")
            in_q_line = False
            section_kind = 0
        else:
            at_line_start = False

    if tracker.partial or tracker.open_tie or not tracker.ins:
        raise ValueError("incomplete native score in R11 clocked annotation")
    if verify:
        body = tok.decode(ids[first:-1])
        if tok.encode(body) != ids[first:-1]:
            raise ValueError("non-reversible BPE encoding for R11 clocked annotation")
        if strip_r11_annotations(body) != native_abc:
            raise ValueError("R11 cue stripping changed native ABC")

    mult = np.float32(natural_end_weight)
    w = [0.0 if ow == 0.0 else float(weights[k]) * float(mult) for ow, k in zip(orig_w, types)]
    return (
        np.asarray(ids, dtype=np.int64),
        np.asarray(w, dtype=np.float32),
        np.asarray(types, dtype=np.uint8),
        np.asarray(kl, dtype=np.bool_),
    )
