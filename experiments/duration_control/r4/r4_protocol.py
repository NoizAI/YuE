"""Native BPE in both directions. The only extra tokens come from R4ClockGuard."""
import re
from functools import lru_cache

import r4_common
import duration_planner as dp
from r2_protocol import prompt_ids, tokenizer, SECTION, describe as native_description
from r4_guard import R4ClockGuard

STANDALONE = re.compile(r"^% \[(?:budget: |left=)\d+q\][ \t]*(?:\r?\n|$)", re.M)
INLINE = re.compile(r"^% \[left=\d+q\] +", re.M)
TERMINAL = re.compile(r"^% \[left=\d+q\][ \t]*(?:\r?\n)?\Z", re.M)


def clean_text(text):
    return INLINE.sub("% ", STANDALONE.sub("", text))


def strip_r4_annotations(abc_text):
    clean = clean_text(abc_text)
    after = dp.parse_abc(clean)
    if clean != abc_text:
        # Native ABC rejects dangling comments even if they convey no music.
        before = dp.parse_abc(TERMINAL.sub("", abc_text))
        if (before.voices, before.unit, before.bpm) != (after.voices, after.unit, after.bpm):
            raise dp.AbcError("clock removal changed native music")
    return clean


def describe(text, truncated=False, **info):
    clean = clean_text(text)
    failure = None
    if not truncated:
        try:
            strip_r4_annotations(text)
        except (ValueError, OverflowError) as e:
            failure = str(e)
    row = native_description(clean, truncated, **info)
    if failure or row["stripped_abc"] != clean:
        row.update(abc_valid=False, error=failure or "foreign annotations")
    return {**row, "raw_abc": text, "stripped_abc": clean}


@lru_cache(8192)
def piece(tok, t):
    return tok.decode([t])


def annotate_r4_for_training(prompt_ids, native_abc, target_s, *, tok=None, vanilla=False,
                             verify=True):
    """Return full ids, first target position, weights, decision classes and KL mask in full positions."""
    tok = tok or tokenizer()
    ids = list(prompt_ids)
    first = len(ids)
    if ids[0] != dp.EOD or ids[-1] != dp.ABC_START:
        raise ValueError("invalid native prefix")
    if STANDALONE.search(native_abc) or INLINE.search(native_abc):
        raise ValueError("expected a native score")
    weights = [0.] * first
    types = [0] * first
    raw = tok.encode(native_abc)
    if vanilla:
        ids.extend(raw + [dp.ABC_END])
        return (ids, first, weights + [1.] * (len(raw)+1), [0] * len(ids),
                [0] * first + [1] * (len(raw)+1))
    tracker = R4ClockGuard(target_s)
    closing_next = False
    section_until = section_type = 0
    for j, t in enumerate(raw + [dp.ABC_END]):
        kind = 3 if closing_next else section_type if j < section_until else 0
        ids.append(t)
        types.append(kind)
        weights.append((1., 1.5, 4., 6.)[kind])
        closing_next = False
        if t == dp.ABC_END:
            break
        forced = tracker.feed(piece(tok, t))
        if tracker.error:
            raise ValueError(tracker.error)
        if forced:
            extra = tok.encode(forced)
            ids.extend(extra)
            types.extend([0] * len(extra))
            weights.extend([0.] * len(extra))
            if tracker.event == "section":
                section_type = 2 if tracker.R <= tracker.W_close else 1
                name = SECTION.match(tok.decode(raw[j:j+32]))
                if not name:
                    raise ValueError("missing section name")
                section = tok.encode(name[1])
                section_until = j + 1 + len(section)
                if raw[j+1:section_until] != section:
                    raise ValueError("section name straddles BPE boundary")
            closing_next = tracker.event == "closing"
    if tracker.partial or tracker.open_tie or not tracker.ins:
        raise ValueError("incomplete native score")
    if verify:
        text = tok.decode(ids[first:-1])
        if tok.encode(text) != ids[first:-1] or strip_r4_annotations(text) != native_abc:
            raise ValueError("non-reversible BPE clock annotation")
    return ids, first, weights, types, [int(w == 1.) for w in weights]
