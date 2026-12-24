"""Shared R5 paths, exclusion inputs, progress and device ownership boundaries."""
import os
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
sys.path[:0] = [str(HERE.parent / sub) for sub in ("r4", "r2", "")]
from r4_common import BUCKETS, SEED, append, clip_bounds, leaked, read, rows, save, utc, write_rows
from r4_common import Progress as BaseProgress
from r2_prompts import key

ROOT = Path(os.environ.get("YUE2_EXP_ROOT", "/workspace/yue2-exp"))
OUT = ROOT / "r5"
DATA = OUT / "data"
SHARDS = OUT / "shards"
HARVEST = OUT / "harvest"
PROMPTS = OUT / "prompts.json"
if not PROMPTS.exists():
    PROMPTS = ROOT / "r2/prompts.json"
EXCLUSIONS = OUT / "exclusions.json"


def exclusions(held=None):
    held = read(EXCLUSIONS) if held is None else held
    ids, artists = set(map(str, held["ids"])), set(map(str, held["artists"]))
    panel = read(PROMPTS)
    assert (len(ids), len(artists), len(panel)) == (299, 205, 36)
    ids.update(str(p[k]) for p in panel for k in ("source_id", "id"))
    return ids, artists, {key(p["lyrics"]) for p in panel}


def shard_dir(k):
    if k < 0:
        raise ValueError("negative shard index")
    path = SHARDS / f"s{k}"
    path.mkdir(parents=True, exist_ok=True)
    return path


def validate_shard(k, count):
    if not 0 <= k < count:
        raise ValueError(f"invalid shard {k} of {count}")


class Progress(BaseProgress):
    def __init__(self, stage, total, unit="songs", initial=0, path=None):
        self.path = path or OUT / "progress.json"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        super().__init__(stage, total, unit, initial)

    def update(self, completed=None, **stats):
        if completed is not None:
            self.n = completed
        self.stats.update(stats)
        self.last = now = time.time()
        elapsed = max(.001, now - self.start)
        rate = (self.n - self.initial) / elapsed
        obj = dict(t=now, stage=self.stage, step=self.n, total=self.total, unit=self.unit,
                   elapsed_s=round(elapsed, 2), throughput_per_s=rate, per_min=60 * rate,
                   eta_s=round((self.total - self.n) / rate) if rate else None,
                   decoded_tokens=self.tokens, worker_pid=os.getpid())
        save(self.path, {**obj, **self.stats})


def components(items, identities):
    """Union by row index. Even a collaboration linking two earlier groups stays intact."""
    parent = list(range(len(items)))
    owner = {}

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, row in enumerate(items):
        for identity in identities(row):
            a, b = root(i), root(owner.setdefault(identity, i))
            parent[max(a, b)] = min(a, b)
    groups = defaultdict(list)
    for i, row in enumerate(items):
        groups[root(i)].append(row)
    return list(groups.values())


def gpu_uuids():
    result = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader"], text=True, timeout=10)
    return [s.strip() for s in result.splitlines() if s.strip()]


def barrier(gpu_index_or_uuid):
    import pynvml as nv

    nv.nvmlInit()
    try:
        arg = str(gpu_index_or_uuid)
        handle = (nv.nvmlDeviceGetHandleByIndex(int(arg)) if arg.isdecimal()
                  else nv.nvmlDeviceGetHandleByUUID(arg.encode()))
        deadline = time.monotonic() + 60
        while True:
            pids = [p.pid for p in nv.nvmlDeviceGetComputeRunningProcesses(handle)]
            # v1 includes ~405 MiB of permanent driver reservations on the 5090.
            # v2 separates those from used VRAM, matching nvidia-smi memory.used.
            used = nv.nvmlDeviceGetMemoryInfo(handle, version=nv.nvmlMemory_v2).used / 2**20
            if not pids and used < 128:
                return
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"{arg} still busy, {pids=}, {used:.1f} MiB")
            time.sleep(min(1, remaining))
    finally:
        nv.nvmlShutdown()
