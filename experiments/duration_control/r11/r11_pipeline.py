"""R11 4-GPU synchronized pipeline: Track 1 (Guard-v9) -> clean_natural_v11 -> Track 2 (4-arm R11)."""
from __future__ import annotations

import argparse
import fcntl
import os
import shlex
import signal
import subprocess
import sys
import time
from pathlib import Path

import r11_common  # noqa: F401
from r11_common import CLEAN_V11, HERE, OUT, RUNS, SHARDS, read, save, utc
from r5_common import gpu_uuids
from r5_data_pipeline import Telemetry, stop_workers

STAGGER = 5
INTERVAL = 15

TRACK1_JOBS = [
    ("Base-Guard-v9-Bo4-T4", "base_v9_bo4", 0),
    ("R9-A-v9-CBo2-T4", "r9a_v9", 1),
    ("R10-C-v9-CBo2-T4", "r10c_v9", 2),
    ("Base-Guard-v9-N1-T4", "base_v9_n1", 3),
]

R11_ARMS = {
    "R11-A": dict(gpu=0, clocked=False, start_layer=16, target_scope="attn", rank=8, alpha=16, lr=4.5e-5, beta=0.15, weights="1.0,3.0,5.0,6.0", epochs=4),
    "R11-B": dict(gpu=1, clocked=True,  start_layer=16, target_scope="attn", rank=8, alpha=16, lr=5.0e-5, beta=0.15, weights="1.0,3.0,5.0,6.0", epochs=4),
    "R11-C": dict(gpu=2, clocked=True,  start_layer=12, target_scope="attn", rank=8, alpha=16, lr=4.0e-5, beta=0.18, weights="1.0,3.0,5.0,6.0", epochs=4),
    "R11-D": dict(gpu=3, clocked=True,  start_layer=16, target_scope="attn", rank=16, alpha=32, lr=4.0e-5, beta=0.10, weights="1.0,3.0,5.0,6.0", epochs=4),
}


def worker_env(gpu: int):
    cache = OUT / "cache" / f"gpu{gpu}"
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES=str(gpu),
        CUDA_DEVICE_ORDER="PCI_BUS_ID",
        PYTHONUNBUFFERED="1",
        PYTHONDONTWRITEBYTECODE="1",
    )
    for name, sub in (("TORCHINDUCTOR_CACHE_DIR", "inductor"), ("TRITON_CACHE_DIR", "triton"), ("TMPDIR", "tmp"), ("XDG_CACHE_HOME", "cache")):
        p = cache / sub
        p.mkdir(parents=True, exist_ok=True)
        env[name] = str(p)
    env.setdefault("HF_HOME", "/workspace/hf_cache")
    env.setdefault("OMP_NUM_THREADS", "2")
    env.setdefault("MKL_NUM_THREADS", "2")
    return env


def launch(name: str, cmd: list[str], env=None):
    path = OUT / "logs" / f"{name}.log"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as log:
        print(utc(), shlex.join(cmd), file=log, flush=True)
        return subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True)


def sample_gpus(box):
    try:
        if box[0] is None:
            box[0] = Telemetry(gpu_uuids())
        return box[0].sample()
    except (OSError, ValueError, KeyError, subprocess.SubprocessError):
        box[0] = None
        return []


def run_track1(box):
    started = time.monotonic()
    children = {}
    states = {}
    for name, mode, gpu in TRACK1_JOBS:
        if (RUNS / name / "summary.json").exists():
            res = read(RUNS / name / "summary.json")
            states[name] = dict(gpu=gpu, status=res["status"], flacs=res["flacs"], reused=True)
            continue
        cmd = [sys.executable, str(HERE / "r11_eval_arm.py"), "track1", "--mode", mode]
        children[name] = launch(name, cmd, worker_env(gpu))
        states[name] = dict(gpu=gpu, status="running", pid=children[name].pid, started=utc())
        time.sleep(STAGGER)
    try:
        while children:
            for name, child in list(children.items()):
                code = child.poll()
                if code is not None:
                    del children[name]
                    if code == 0 and (RUNS / name / "summary.json").exists():
                        res = read(RUNS / name / "summary.json")
                        states[name].update(status=res["status"], flacs=res["flacs"], product=res.get("product"), finished=utc())
                    else:
                        states[name].update(status="failed", exit_code=code, finished=utc())
            gpus = sample_gpus(box)
            for name in states:
                p = RUNS / name / "progress.json"
                if states[name]["status"] == "running" and p.exists():
                    try:
                        snap = read(p)
                        states[name].update({kk: vv for kk, vv in snap.items() if kk not in ("status", "gpu", "pid")})
                    except (OSError, ValueError):
                        pass
            st = "running" if children else ("ok" if all(s["status"] == "ok" for s in states.values()) else "partial")
            save(OUT / "status.json", dict(status=st, phase="track1_guard_v9", utc=utc(), elapsed_s=time.monotonic() - started, gpus=gpus, workers=states))
            if children:
                time.sleep(INTERVAL)
    except BaseException:
        stop_workers(children)
        raise
    save(OUT / "track1_done.json", dict(utc=utc(), workers=states))
    if any(s["status"] == "failed" for s in states.values()):
        raise RuntimeError(f"track1 failed: {states}")
    return states


def run_data(bo_jobs: int, box):
    started = time.monotonic()
    if not (SHARDS / "catalog_summary.json").exists():
        save(OUT / "status.json", dict(status="preparing", phase="data", utc=utc(), elapsed_s=0.0))
        subprocess.run([sys.executable, str(HERE / "r11_gen_data.py"), "prepare_catalog", "--bo-jobs", str(bo_jobs), "--num-shards", "4"], check=True)
    children = {}
    states = {f"shard_{k}": dict(gpu=k, status="queued") for k in range(4)}
    for k in range(4):
        cmd = [sys.executable, str(HERE / "r11_gen_data.py"), "shard", "--shard-id", str(k), "--num-shards", "4"]
        children[f"shard_{k}"] = launch(f"data_shard_{k}", cmd, worker_env(k))
        states[f"shard_{k}"].update(status="running", pid=children[f"shard_{k}"].pid, started=utc())
        time.sleep(STAGGER)
    try:
        while children:
            for name, child in list(children.items()):
                code = child.poll()
                if code is not None:
                    del children[name]
                    states[name].update(exit_code=code, finished=utc(), status="ok" if code == 0 else "failed")
            gpus = sample_gpus(box)
            for k in range(4):
                p = SHARDS / f"shard_{k}_progress.json"
                if p.exists():
                    try:
                        snap = read(p)
                        states[f"shard_{k}"].update({kk: vv for kk, vv in snap.items() if kk != "status"})
                    except (OSError, ValueError):
                        pass
            st = "running" if children else ("ok" if all(s["status"] == "ok" for s in states.values()) else "failed")
            save(OUT / "status.json", dict(status=st, phase="data_harvest", utc=utc(), elapsed_s=time.monotonic() - started, gpus=gpus, workers=states))
            if children:
                time.sleep(INTERVAL)
    except BaseException:
        stop_workers(children)
        raise
    if any(s["status"] != "ok" for s in states.values()):
        raise RuntimeError(f"data shards failed: {states}")
    save(OUT / "status.json", dict(status="preparing", phase="build_v11", utc=utc(), elapsed_s=time.monotonic() - started))
    subprocess.run([sys.executable, str(HERE / "r11_build_data.py"), "--num-shards", "4"], check=True)
    return read(CLEAN_V11 / "data_summary.json")


def arm_cmd(arm: str):
    cfg = R11_ARMS[arm]
    folder = str(RUNS / arm)
    if (RUNS / arm / "summary.json").exists():
        return None
    clk = ["--clocked"] if cfg["clocked"] else []
    train = [
        sys.executable, str(HERE / "r11_train_lora.py"),
        "--run-name", arm, "--out-dir", folder, "--data-dir", str(CLEAN_V11),
        "--epochs", str(cfg["epochs"]), "--save-every-epoch", *clk,
        "--start-layer", str(cfg["start_layer"]), "--target-scope", cfg["target_scope"],
        "--rank", str(cfg["rank"]), "--alpha", str(cfg["alpha"]),
        "--lr", str(cfg["lr"]), "--beta", str(cfg["beta"]), "--weights", cfg["weights"],
    ]
    ev_cmd = [sys.executable, str(HERE / "r11_eval_arm.py"), "arm", "--arm-name", arm, "--run-dir", folder, "--data-dir", str(CLEAN_V11), *clk]
    if (RUNS / arm / "training.json").exists() and read(RUNS / arm / "training.json").get("finished"):
        return ev_cmd
    return ["bash", "-c", shlex.join(train) + " && exec " + shlex.join(ev_cmd)]


def run_train_eval(data_summary, box):
    started = time.monotonic()
    # Parity check on clocked mode before launching 4 GPUs.
    save(OUT / "status.json", dict(status="preparing", phase="parity", utc=utc(), data=data_summary))
    subprocess.run(
        [sys.executable, str(HERE / "r11_train_lora.py"), "--parity-check", "--clocked", "--data-dir", str(CLEAN_V11), "--start-layer", "16", "--target-scope", "attn", "--rank", "8", "--alpha", "16", "--beta", "0.15"],
        env=worker_env(0),
        check=True,
    )
    children = {}
    states = {name: dict(gpu=cfg["gpu"], status="queued") for name, cfg in R11_ARMS.items()}
    for name, cfg in R11_ARMS.items():
        cmd = arm_cmd(name)
        if cmd is None:
            res = read(RUNS / name / "summary.json")
            states[name].update(status=res["status"], best_epoch=res.get("best_epoch"), flacs=res.get("flacs"), reused=True)
            continue
        children[name] = launch(name, cmd, worker_env(cfg["gpu"]))
        states[name].update(status="running", pid=children[name].pid, started=utc())
        time.sleep(STAGGER)
    try:
        while children:
            for name, child in list(children.items()):
                code = child.poll()
                if code is not None:
                    del children[name]
                    states[name].update(exit_code=code, finished=utc())
                    if code == 0 and (RUNS / name / "summary.json").exists():
                        res = read(RUNS / name / "summary.json")
                        states[name].update(status=res["status"], best_epoch=res.get("best_epoch"), flacs=res.get("flacs"), product=res.get("product"), t1_MAE_s=res.get("t1_MAE_s"), t1_slope=res.get("t1_slope"))
                    else:
                        states[name].update(status="failed", error=f"exit {code}")
            gpus = sample_gpus(box)
            for name in R11_ARMS:
                p = RUNS / name / "progress.json"
                if states[name]["status"] == "running" and p.exists():
                    try:
                        snap = read(p)
                        states[name].update({kk: vv for kk, vv in snap.items() if kk not in ("status", "gpu", "pid")})
                    except (OSError, ValueError):
                        pass
            if children:
                st = "running"
            else:
                sset = {s["status"] for s in states.values()}
                st = "complete" if sset <= {"ok"} else ("partial" if sset & {"ok", "partial"} else "failed")
            save(OUT / "status.json", dict(status=st, phase="train_eval_r11", utc=utc(), elapsed_s=time.monotonic() - started, gpus=gpus, workers=states, data=data_summary))
            if children:
                time.sleep(INTERVAL)
    except BaseException:
        stop_workers(children)
        raise
    return st


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phase", choices=("track1", "data", "train_eval", "all"), default="all")
    p.add_argument("--bo-jobs", type=int, default=960)
    args = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    box = [None]
    with open(f"/tmp/yue2-r11-pipeline-{os.getuid()}.lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        signal.signal(signal.SIGTERM, signal.default_int_handler)
        try:
            ds = None
            if args.phase in ("track1", "all"):
                run_track1(box)
            if args.phase in ("data", "all"):
                ds = read(CLEAN_V11 / "data_summary.json") if (CLEAN_V11 / "data_summary.json").exists() else run_data(args.bo_jobs, box)
            if args.phase in ("train_eval", "all"):
                ds = ds or read(CLEAN_V11 / "data_summary.json")
                final = run_train_eval(ds, box)
                return int(final not in ("complete", "ok"))
            return 0
        except BaseException as exc:
            save(OUT / "status.json", dict(status="failed", phase=args.phase, utc=utc(), error=repr(exc)))
            raise


if __name__ == "__main__":
    sys.exit(main())
