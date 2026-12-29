"""Unified BPE annotator for R12 using unambiguous `% [end=XXs]\\n` closing cues."""
from __future__ import annotations

import numpy as np

import r12_common  # noqa: F401
from r12_common import R12_ANY_CUE_RE, strip_r12_annotations
from r12_guard import GuardV12
from r4_protocol import piece, prompt_ids, tokenizer
from r7_train_lora import annotate_r7


def annotate_r12(
    row: dict,
    weights: tuple[float, float, float, float],
    replay_ce_weight: float = 0.0,
    clocked: bool = True,
    replay: bool | None = None,
    natural_end_weight: float = 1.0,
    verify: bool = True,
):
    """Exact teacher-forced annotation matching GuardV12 inference token-for-token.

    - `replay=True`: native prompt (no `[Duration]`), vanilla ABC, zero clocks, `kl=1`.
    - `replay=False, clocked=False`: delegates to `annotate_r7`.
    - `replay=False, clocked=True`: injects `% [left=XXs]` section cues + standalone
      `% [end=XXs]\\n` closing cues with `weight=0, kl=0`; assigns `type=1, kl=0` to header `Q:`,
      mid-song section names, and the single native decision token immediately following
      `% [end=XXs]\\n`; `type=2, kl=0` to `outro`; `type=3, kl=0` to terminal `ABC_END`.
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
    if R12_ANY_CUE_RE.search(native_abc):
        raise ValueError("expected unannotated native ABC input for R12")
    prefix = prompt_ids(row, tok, True)
    first = len(prefix)
    raw = tok.encode(native_abc)
    tracker = GuardV12(
        float(row["target_s"]),
        mode="r12_clock_only",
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
    after_closing = False

    for j, t in enumerate(raw + [dp.ABC_END]):
        is_eos = t == dp.ABC_END
        piece_str = "" if is_eos else piece(tok, t)
        if is_eos:
            ids.append(t)
            orig_w.append(1.0)
            types.append(3)
            kl.append(0)
            break

        if at_line_start and not in_q_line and len(tracker.header) < 8:
            st = piece_str.lstrip(" \t")
            if st.startswith("Q:") or (st == "Q" and tok.decode(raw[j:j + 4]).lstrip(" \t").startswith("Q:")):
                in_q_line = True

        if section_kind:
            kind = section_kind
            kl_flag = 0
            after_closing = False
        elif in_q_line:
            kind = 1
            kl_flag = 0
            after_closing = False
        elif after_closing:
            # First native decision token right after `% [end=XXs]\n` (e.g. `%` or `V`).
            kind = 1
            kl_flag = 0
            after_closing = False
        else:
            kind = 0
            kl_flag = 1

        ids.append(t)
        orig_w.append(1.0)
        types.append(kind)
        kl.append(kl_flag)

        forced = tracker.feed(piece_str)
        if tracker.error:
            raise ValueError(f"GuardV12 tracker error during annotation: {tracker.error}")
        if forced:
            extra = tok.encode(forced)
            ids.extend(extra)
            orig_w.extend([0.0] * len(extra))
            types.extend([0] * len(extra))
            kl.extend([0] * len(extra))
            if tracker.event == "section_cue":
                peek = tok.decode(raw[j + 1:min(j + 16, len(raw))])
                line_tail = peek.split("\n", 1)[0].strip().lower()
                section_kind = 2 if line_tail.startswith("outro") else 1
            elif tracker.event == "closing":
                after_closing = True

        if "\n" in piece_str:
            at_line_start = piece_str.endswith("\n")
            in_q_line = False
            section_kind = 0
        else:
            at_line_start = False

    if tracker.partial or tracker.open_tie or not tracker.ins:
        raise ValueError("incomplete native score in R12 clocked annotation")
    if verify:
        body = tok.decode(ids[first:-1])
        if tok.encode(body) != ids[first:-1]:
            raise ValueError("non-reversible BPE encoding for R12 clocked annotation")
        if strip_r12_annotations(body) != native_abc:
            raise ValueError("R12 cue stripping changed native ABC")

    mult = np.float32(natural_end_weight)
    w = [0.0 if ow == 0.0 else float(weights[k]) * float(mult) for ow, k in zip(orig_w, types)]
    return (
        np.asarray(ids, dtype=np.int64),
        np.asarray(w, dtype=np.float32),
        np.asarray(types, dtype=np.uint8),
        np.asarray(kl, dtype=np.bool_),
    )
