"""Reconstruct only pruned Phase A inputs by their original manifest paths.

Never submit a recovered identity to the new-song harvest. No candidate discovery
or metadata extraction happens here. Transfer the small tagger windows by part.
"""
import fcntl
import os
import shlex
import shutil
import subprocess
import tarfile
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

from r4_common import ROOT, read, save, utc
from r4_harvest_s3 import SCRATCH, SOURCE, clip

DEST = "/workspace/yue2-exp/r4/phase_a"
LOCAL = SCRATCH/"phase_a"


def restore(part, files):
    path = LOCAL/part
    path.mkdir(exist_ok=True)
    if (path/"delivered.json").exists():
        return len(files)
    wanted = {name: x for name, x in files.items() if not (path/(x["id"]+".flac")).is_file()}
    raw = path/"current.flac"
    if wanted:
        with subprocess.Popen(["zstdcat", str(SOURCE/next(iter(files.values()))["archive"])],
                              stdout=-1, bufsize=2**20) as proc:
            try:
                with tarfile.open(mode="r|", fileobj=proc.stdout, bufsize=256*1024) as tar:
                    for member in tar:
                        name = member.name.removeprefix("./")
                        if name not in wanted or not member.isfile():
                            continue
                        x = wanted.pop(name)
                        try:
                            with raw.open("wb") as f:
                                shutil.copyfileobj(tar.extractfile(member), f, 2**20)
                            tmp = path/"clip.tmp.flac"
                            clip(raw, tmp, x["seconds"])
                            tmp.replace(path/(x["id"]+".flac"))
                        finally:
                            raw.unlink(missing_ok=True)
                        if not wanted:
                            break
            finally:
                proc.stdout.close()
                if proc.poll() is None:
                    proc.terminate()
        if wanted:
            raise IOError(f"missing in {part}: {list(wanted)[:2]}")
    ssh = os.environ["R4_SSH"]
    subprocess.run(["rsync", "-az", "--timeout=180", "--include=*.flac", "--exclude=*", "-e", ssh,
                    f"{path}/", f"root@68.164.57.42:{DEST}/"], check=True)
    save(path/"delivered.json", dict(part=part, count=len(files), utc=utc()))
    return len(files)


def main():
    start = time.monotonic()
    ids = set(read(SCRATCH/"missing_ids.json"))
    excluded = read(ROOT/"r4_harvest/exclusions.json")
    assert len(ids) == 1113 and ids.isdisjoint(excluded["ids"])
    parts = defaultdict(dict)
    for x in read(ROOT/"qq_selection_manifest.json")["items"]:
        if x["id"] in ids:
            assert x["file"].endswith("/"+x["id"]+".flac")
            parts[x["part"]][x["file"]] = x
    assert sum(map(len, parts.values())) == len(ids)
    remote = [*shlex.split(os.environ["R4_SSH"]), "root@68.164.57.42"]
    identity = ('test "$(hostname)" = b698b8d5faa7 && test "$(id -un)" = root && '
                'test "$(nvidia-smi --query-gpu=uuid --format=csv,noheader)" = GPU-89987bed-622e-7398-f765-332f4248bb66')
    subprocess.run([*remote, f"{identity} && mkdir -p {DEST} && test ! -e {DEST}/DONE.json"], check=True)
    total = 0
    print("Phase A", utc(), len(ids), "missing inputs from", len(parts), "original parts", flush=True)
    with ThreadPoolExecutor(8) as pool:
        tasks = {pool.submit(restore, p, files):p for p,files in parts.items()}
        for future in as_completed(tasks):
            total += future.result()
            elapsed = time.monotonic()-start
            state = dict(utc=utc(), pid=os.getpid(), part=tasks[future], restored=total, total=len(ids),
                         per_min=total*60/elapsed, eta_s=round((len(ids)-total)*elapsed/total))
            save(LOCAL/"progress.json", state)
            print(state, flush=True)
    assert total == len(ids)
    subprocess.run([*remote, f"{identity} && cd {DEST} && test $(ls -1 *.flac | wc -l) = {total} "
                    "&& cat >.DONE.tmp && mv .DONE.tmp DONE.json"],
                   input=(LOCAL/"progress.json").read_bytes(), check=True)
    save(LOCAL/"DONE.json", state)


if __name__ == "__main__":
    LOCAL.mkdir(exist_ok=True)
    with (LOCAL/"restore.lock").open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main()
