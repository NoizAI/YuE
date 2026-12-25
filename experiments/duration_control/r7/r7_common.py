"""Paths and metrics shared by R7 unclocked ultra-gold distillation."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = Path(__file__).resolve().parents[4]
OUT = EXP / "r7"
DATA = OUT / "data"
RUNS = OUT / "runs"
CLEAN_V7 = DATA / "clean_unclocked_v7"
CLEAN_BO6 = EXP / "r6/data/clean_bo6"

_paths = [str(p) for p in (EXP / "YuE/src", HERE, HERE.parent / "r6", HERE.parent / "r5",
                           HERE.parent / "r4", HERE.parent / "r2", HERE.parent)]
sys.path[:0] = _paths

from r6_common import (  # noqa: E402,F401
    BUCKETS, CLEAN_MIX_SRC, PROMPTS, SEED, Progress, append, bar_density,
    lyric_coverage, norm_lyrics_key, read, rows, save, save_text, utc, write_rows,
)

sys.path[:] = list(dict.fromkeys(_paths + sys.path))
