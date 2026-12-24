"""Four independent workers per GPU stage. Stop at the data-ready handoff."""
import argparse
import fcntl
import os
import shutil
import signal
import subprocess
import sys
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import suppress
from pathlib import Path

from r5_common import HERE, OUT, barrier, gpu_uuids, read, save, shard_dir, utc

COUNT = 4
STAGES = ("tag_audio", "tag_text_section", "tag_text_curate", "pool1", "pool2", "data_ready")
GPU_STAGES = {
    "tag_audio": ("r5_tag_audio.py", "--num-shards", str(COUNT), "--prepared"),
    "tag_text_section": ("r5_tag_text.py", "section", "--num-shards", str(COUNT)),
    "pool1": ("r5_gen_data.py", "pool1"),
    "pool2": ("r5_gen_data.py", "pool2"),
}


def mem_available():
    with open("/proc/meminfo") as f:
        return next(int(line.split()[1]) // 1024 for line in f if line.startswith("MemAvailable:"))


class Telemetry:
    def __init__(self, devices):
        self.devices = devices
        self.history = {d: deque() for d in devices}
        self.peak = dict.fromkeys(devices, 0)
        self.low_since = {}

    def sample(self):
        text = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=uuid,utilization.gpu,memory.used,memory.total",
             "--format=csv,noheader,nounits"], text=True, timeout=8)
        now = time.monotonic()
        values = {}
        for line in text.splitlines():
            uid, util, used, total = (s.strip() for s in line.split(","))
            hist = self.history[uid]
            hist.append((now, int(util)))
            while hist[0][0] <= now-60:
                hist.popleft()
            avg = sum(u for _, u in hist) / len(hist)
            if avg >= 40:
                self.low_since.pop(uid, None)
            else:
                self.low_since.setdefault(uid, now)
            self.peak[uid] = max(int(used), self.peak[uid])
            values[uid] = dict(uuid=uid, util=int(util), used_mib=int(used), peak_mib=self.peak[uid],
                               total_mib=int(total), avg60=round(avg, 2),
                               low_s=round(now-self.low_since.get(uid, now)))
        return [values[d] for d in self.devices]


class ShardError(RuntimeError):
    def __init__(self, shard, code, reason):
        super().__init__(reason)
        self.shard, self.code = shard, code


def stop_workers(workers):
    # Each worker owns a new process group, including any vLLM child processes.
    groups = [p for p in workers.values() if p.poll() is None]
    for p in groups:
        with suppress(ProcessLookupError):
            os.killpg(p.pid, signal.SIGTERM)
    deadline = time.monotonic() + 10
    for p in groups:
        try:
            p.wait(timeout=max(0, deadline-time.monotonic()))
        except subprocess.TimeoutExpired:
            with suppress(ProcessLookupError):
                os.killpg(p.pid, signal.SIGKILL)
            p.wait(timeout=5)


class Supervisor:
    def __init__(self, stage):
        self.stage = stage
        self.started = time.monotonic()
        self.workers = {}
        self.status = {}
        self.telemetry = None

    def publish(self, status="running", **fields):
        shards, completed, total = [], 0, 0
        rate = 0.
        etas, warnings = [], []
        gpus = self.telemetry.sample()
        for k in range(COUNT):
            path = shard_dir(k) / "progress.json"
            proc = self.workers.get(k)
            info = read(path) if path.exists() else {}
            if proc is not None and (info.get("stage") != self.stage or info.get("worker_pid") != proc.pid):
                info = {}
            if proc is not None:
                completed += info.get("step", 0)
                total += info.get("total", 0)
                if proc.returncode is None:
                    rate += info.get("throughput_per_s", 0.)
                    etas.append(info.get("eta_s"))
                    if time.monotonic() - self.stage_start >= 300:
                        if not info.get("throughput_per_s") or gpus[k]["avg60"] < 40:
                            warnings.append(f"check progress and GPU utilization on shard {k}")
            shards.append(dict(shard=k, pid=proc.pid if proc else None,
                               exit_code=proc.returncode if proc else None, progress=info))
        eta = max(etas) if etas and all(x is not None for x in etas) else None
        self.status = dict(status=status, stage=self.stage, utc=utc(), wall_s=round(time.monotonic()-self.started, 2),
                           shards=shards, gpus=gpus, mem_available_mib=mem_available(),
                           disk_free_gb=round(shutil.disk_usage(OUT).free / 1e9, 3),
                           completed=completed, total=total, per_min=round(60*rate, 3), eta_s=eta,
                           warnings=warnings, **fields)
        save(OUT / "status.json", self.status)

    def launch(self, k):
        env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1",
                   HF_HOME="/workspace/hf_cache", HF_HUB_OFFLINE="1", CUDA_DEVICE_ORDER="PCI_BUS_ID")
        if k is None:
            path = OUT / "tag_text_curate.log"
            command = ("r5_tag_text.py", "curate", "--num-shards", str(COUNT), "--short-target", "1200")
            env["CUDA_VISIBLE_DEVICES"] = ""
        else:
            path = shard_dir(k) / f"{self.stage}.log"
            command = (*GPU_STAGES[self.stage], "--shard", str(k))
            env["CUDA_VISIBLE_DEVICES"] = str(k)
            env.setdefault("OMP_NUM_THREADS", "2")
            env.setdefault("MKL_NUM_THREADS", "2")
        script, *args = command
        with path.open("a") as log:
            print(utc(), self.stage, k, file=log, flush=True)
            self.workers[k] = subprocess.Popen([sys.executable, str(HERE / script), *args], env=env,
                                               stdout=log, stderr=subprocess.STDOUT, start_new_session=True)

    def run_workers(self):
        gpu = self.stage in GPU_STAGES
        count = COUNT if gpu else 1
        self.stage_start = time.monotonic()
        next_launch = next_sample = self.stage_start
        while True:
            for k, p in self.workers.items():
                if p.poll() not in (None, 0):
                    raise ShardError(k, p.returncode, f"{self.stage} shard {k} failed")
            if len(self.workers) == count and all(p.returncode == 0 for p in self.workers.values()):
                self.publish(operation="barrier" if gpu else "complete")
                break
            now = time.monotonic()
            if len(self.workers) < count and now >= next_launch:
                self.launch(len(self.workers) if gpu else None)
                next_launch = now + 5
            if now >= next_sample:
                self.publish(operation="workers")
                next_sample = now + 10
            deadline = min(next_launch, next_sample) if len(self.workers) < count else next_sample
            time.sleep(max(0, deadline-time.monotonic()))
        self.workers.clear()

    def wait_for_release(self):
        with ThreadPoolExecutor(COUNT) as executor:
            checks = {executor.submit(barrier, d): k for k, d in enumerate(self.telemetry.devices)}
            for task in as_completed(checks):
                if task.exception():
                    raise ShardError(checks[task], 1, str(task.exception()))

    def run(self):
        try:
            devices = gpu_uuids()
            if len(set(devices)) != COUNT or len(devices) != COUNT:
                raise RuntimeError("expected four distinct GPUs")
            self.telemetry = Telemetry(devices)
            for stage in STAGES[STAGES.index(self.stage):]:
                self.stage = stage
                if stage == "data_ready":
                    counts = {}
                    for name in ("pool1", "pool2"):
                        reports = [read(shard_dir(k) / f"{name}_summary.json") for k in range(COUNT)]
                        min_acc = 900 if name == "pool2" else 920
                        if not all(r["accepted"] >= min_acc for r in reports):
                            raise ValueError(f"incomplete {name}")
                        counts[name + "_accepted"] = sum(r["accepted"] for r in reports)
                    self.publish("data_ready", **counts)
                    return 0
                if stage == "tag_audio":
                    from r5_tag_audio import prepare
                    self.publish(operation="partition")
                    prepare(COUNT)
                self.run_workers()
                if stage in GPU_STAGES:
                    self.wait_for_release()
        except BaseException as exc:
            stop_workers(self.workers)
            code = getattr(exc, "code", 1) or 1
            self.status.update(status="failed", stage=self.stage, failed_stage=self.stage,
                               failed_shard=getattr(exc, "shard", None), exit_code=code,
                               error=str(exc), utc=utc(), wall_s=round(time.monotonic()-self.started, 2))
            save(OUT / "status.json", self.status)
            raise


def interrupted(signum, frame):
    raise ShardError(None, -signum, f"received signal {signum}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--from-stage", choices=STAGES, default=STAGES[0])
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    with Path("/tmp/yue2_r5_data.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for sig in (signal.SIGTERM, signal.SIGINT):
            signal.signal(sig, interrupted)
        return Supervisor(args.from_stage).run()


if __name__ == "__main__":
    sys.exit(main())
