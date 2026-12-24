"""Mounted QQ archive stream. Keep at most one raw track per worker."""
import fcntl
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tarfile
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, wait
from pathlib import Path

from r4_common import ROOT, clip_bounds, exclusions, leaked, read, save, utc
from align_lrc_abc import metadata

SOURCE = Path("/mnt/s3/noiz-storage/data/pengjun/vae/music_batch2")
DST = ROOT / "r4_harvest"
SCRATCH = Path("/var/tmp/yue2_r4_67701528")
REMOTE = "/workspace/yue2-exp/r4/harvest"
MINOR = re.compile(r"粤语|日语|韩语|西班牙语|法语|德语|意大利语|葡萄牙语|Cantonese|Japanese|Korean|Spanish|French|German|Italian|Portuguese", re.I)
GENRE = re.compile(r"rock|jazz|r\s*&\s*b|folk|country|rap|hip[ -]?hop|alternative|electronic|dance|blues|reggae|latin|soundtrack|摇滚|爵士|民谣|乡村|说唱|电子|舞曲|蓝调|雷鬼|拉丁|原声", re.I)


def inventory(i):
    part = f"{i:03}"
    prefix = "duration-spectrum-20261102" if i <= 38 else "increment-039-076-20261107"
    archive = f"qq_singing_80k_part_{part}_of_080.tar.zst"
    count, records = 0, {}
    with (SOURCE / "analysis" / prefix / "parts" / part / "rows.jsonl").open("rb") as f:
        for line in f:
            item = json.loads(line)
            sid, seconds = str(item["id"]), item["seconds"]
            assert item["archive"] == archive and sid.isdigit() and sid not in records
            count += seconds < 120
            if 30 <= seconds <= 300:
                records[sid] = dict(id=sid, part=part, archive=archive, seconds=seconds)
    return count, part, records


def select():
    out = DST / "selection.json"
    if out.exists():
        return read(out)
    with ThreadPoolExecutor(8) as pool:
        ranks = sorted(pool.map(inventory, range(25, 77)), key=lambda x: (-x[0], x[1]))
    selected = {p: records for _, p, records in ranks[:16]}
    print([(p, n) for n, p, _ in ranks[:16]], flush=True)
    assert len({i for group in selected.values() for i in group}) == sum(map(len, selected.values()))
    save(out, dict(counts={p: n for n, p, _ in ranks}, selected=selected))
    return read(out)


def clip(raw, path, seconds):
    import soundfile as sf
    from scipy.signal import resample_poly
    with sf.SoundFile(raw) as f:
        start, duration = clip_bounds(seconds)
        sr = f.samplerate
        f.seek(round(start * sr))
        x = f.read(round(duration * sr), dtype="float32", always_2d=True).mean(1)
        assert abs(len(x) - duration * sr) <= 1
    g = math.gcd(sr, 16000)
    y = resample_poly(x, 16000 // g, sr // g)
    sf.write(path, y, 16000, subtype="PCM_16")


def classify(row, raw, blocked, counts):
    meta, error = metadata(row, raw)
    if not error:
        lyrics = "\n".join(x["text"] for x in meta["lrc_lines"])
        if not meta["singer_ids"]:
            error = "missing_artist"
        elif leaked(dict(id=row["id"], artists=meta["singer_ids"], lyrics=lyrics), blocked):
            error = "held_out"
        elif row["seconds"] >= 120:
            lang = MINOR.search(" ".join(meta["lan"]))
            genre = GENRE.search(" ".join(meta["genre"]))
            if not (lang or genre):
                error = "not_diverse"
            else:
                meta["group"] = (lang or genre)[0].casefold()
    if error:
        counts[error] += 1
        return
    track = raw.get("track_info") or {}
    meta["pub_time"] = track.get("pub_time") or track.get("time_public") or raw.get("pub_time")
    return meta


def extract(part, items, blocked, stats):
    receipt = DST / f"part_{part}.json"
    if receipt.exists():
        stats.update(read(receipt))
        return
    src = SOURCE / next(iter(items.values()))["archive"]
    tmp = SCRATCH / part
    tmp.mkdir(exist_ok=True)
    raw = tmp / "raw.flac"
    counts = Counter()
    metas, audio, done = {}, set(), set()
    groups = defaultdict(list)

    def publish(meta):
        sid = meta["id"]
        start, duration = clip_bounds(meta["seconds"])
        meta.update(clip_path=f"{REMOTE}/{sid}.flac", clip_start_s=start, clip_duration_s=duration)
        dst = DST / f"{sid}.flac"
        shutil.copyfile(tmp / dst.name, dst.with_suffix(".partial"))
        dst.with_suffix(".partial").replace(dst)
        save(DST / f"{sid}.meta.json", meta)
        (tmp / dst.name).unlink()
        stats["clips"] += 1

    with subprocess.Popen(["zstdcat", str(src)], stdout=-1, bufsize=2**20) as proc:
        try:
            with tarfile.open(fileobj=proc.stdout, mode="r|", bufsize=256*1024) as tar:
                for member in tar:
                    stats["bytes"] = member.offset
                    name = Path(member.name)
                    sid = name.stem
                    if not member.isfile() or sid not in items or name.suffix not in (".flac", ".json"):
                        continue
                    assert sid not in done
                    candidate = tmp / f"{sid}.flac"
                    if name.suffix == ".json":
                        assert sid not in metas
                        metas[sid] = classify(items[sid], json.load(tar.extractfile(member)), blocked, counts)
                    else:
                        assert sid not in audio
                        audio.add(sid)
                        if sid not in metas or metas[sid]:
                            try:
                                with raw.open("wb") as f:
                                    shutil.copyfileobj(tar.extractfile(member), f, 2**20)
                                clip(raw, candidate, items[sid]["seconds"])
                            finally:
                                raw.unlink(missing_ok=True)
                            stats["extracted"] += 1
                    if sid in audio and sid in metas:
                        done.add(sid)
                        meta = metas.pop(sid)
                        if not meta:
                            candidate.unlink(missing_ok=True)
                        elif "group" in meta:
                            groups[meta.pop("group")].append(meta)
                        else:
                            publish(meta)
            while proc.stdout.read(2**20):
                pass
            if proc.wait() or done != items.keys():
                raise IOError(f"{part} incomplete, missing {len(items.keys() - done)}")
        finally:
            proc.stdout.close()
            if proc.poll() is None:
                proc.terminate()
    short = stats["clips"]
    ranked = sorted((i, group, x["id"], x) for group, songs in groups.items()
                    for i, x in enumerate(sorted(songs, key=lambda s: s["id"])))
    for i, (_, _, sid, x) in enumerate(ranked):
        if i < 50:
            publish(x)
        else:
            (tmp / f"{sid}.flac").unlink()
    stats.update(short=short, diverse=stats["clips"]-short, discarded=counts, done=True)
    save(receipt, stats)


def transfer(result):
    ssh, host = os.environ["R4_SSH"], "root@68.164.57.42"
    import shlex
    remote = [*shlex.split(ssh), host]
    verify = ('test "$(hostname)" = b698b8d5faa7 && test "$(id -un)" = root && '
              'test "$(nvidia-smi --query-gpu=uuid --format=csv,noheader)" = GPU-89987bed-622e-7398-f765-332f4248bb66')
    subprocess.run([*remote, f"{verify} && mkdir -p {REMOTE} && test ! -e {REMOTE}/DONE.json"], check=True)
    subprocess.run(["rsync", "-az", "--timeout=180", "--include=*.flac", "--include=*.meta.json",
                    "--include=part_*.json", "--exclude=*", "-e", ssh, f"{DST}/", f"{host}:{REMOTE}/"], check=True)
    result["utc"] = utc()
    subprocess.run([*remote, f"{verify} && cd {REMOTE} && test $(ls -1 *.meta.json | wc -l) = {result['clips']}"
                    " && cat > .DONE.tmp && mv .DONE.tmp DONE.json"], input=json.dumps(result), text=True, check=True)
    save(DST / "DONE.json", result)


def main():
    blocked = exclusions(read(DST / "exclusions.json"))
    selected = select()["selected"]
    stats = {p: dict(bytes=0, clips=0, extracted=0) for p in selected}
    start = time.monotonic()
    def report(state):
        elapsed = max(.01, time.monotonic()-start)
        total = lambda k: sum(s.get(k, 0) for s in stats.values())
        n = total("done")
        obj = dict(utc=utc(), pid=os.getpid(), state=state, parts_done=f"{n}/16",
                   clips_extracted=total("extracted"), clips=total("clips"), elapsed_s=round(elapsed, 1),
                   clips_per_min=round(total("extracted")*60/elapsed, 1),
                   eta_s=round(elapsed*(16-n)/n) if n else None,
                   **{"MB/s": round(total("bytes")/1e6/elapsed, 1)})
        print(json.dumps(obj), flush=True)
        save(SCRATCH / "progress.json", dict(obj, parts=stats))
        return obj
    with ThreadPoolExecutor(8) as pool:
        pending = [pool.submit(extract, p, recs, blocked, stats[p]) for p, recs in selected.items()]
        failed = []
        while pending:
            ready, pending = wait(pending, timeout=10)
            for job in ready:
                if job.exception():
                    import traceback
                    traceback.print_exception(*((type(job.exception()), job.exception(), job.exception().__traceback__)))
                    failed.append(job)
            report("failed" if failed else "extract")
        if failed:
            failed[0].result()
    result = report("transfer")
    transfer(dict(result, state="done", selected=list(selected),
                  short=sum(s["short"] for s in stats.values()), diverse=sum(s["diverse"] for s in stats.values())))
    report("done")


if __name__ == "__main__":
    with (SCRATCH / "lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main()
