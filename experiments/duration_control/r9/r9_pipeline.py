"""R9 4-GPU pipeline: Base-Guard-v7 eval -> modern data gen -> build v9 -> 4-arm placement ablation."""
import argparse
import fcntl
import os
import shlex
import signal
import subprocess
import sys
import time
from pathlib import Path

from r9_common import CLEAN_V9, HERE, OUT, RUNS, SHARDS, read, save, utc
from r5_common import gpu_uuids
from r5_data_pipeline import Telemetry, stop_workers

STAGGER = 5
INTERVAL = 15

# Taste-preserving LoRA placement ablation (bottom layers / MLP frozen!).
ARMS = {
    "R9-A": dict(gpu=0, start_layer=16, target_scope="attn", rank=8, alpha=16, lr=6e-5,
                 weights="1.0,2.5,4.0,6.0", beta=0.10, natural_end_weight=1.0, replay_ce_weight=0.0, epochs=4),
    "R9-B": dict(gpu=1, start_layer=12, target_scope="attn", rank=8, alpha=16, lr=5e-5,
                 weights="1.0,2.5,4.0,6.0", beta=0.12, natural_end_weight=1.0, replay_ce_weight=0.0, epochs=4),
    "R9-C": dict(gpu=2, start_layer=0,  target_scope="attn", rank=8, alpha=16, lr=4e-5,
                 weights="1.0,2.5,4.0,6.0", beta=0.15, natural_end_weight=1.0, replay_ce_weight=0.0, epochs=4),
    "R9-D": dict(gpu=3, start_layer=12, target_scope="full", rank=4, alpha=8,  lr=4e-5,
                 weights="1.0,2.5,4.0,6.0", beta=0.12, natural_end_weight=1.0, replay_ce_weight=0.0, epochs=4),
}


def worker_env(gpu, root=OUT):
    cache = Path(root) / "cache" / f"gpu{gpu}"
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES=str(gpu),
        CUDA_DEVICE_ORDER="PCI_BUS_ID",
        PYTHONUNBUFFERED="1",
        PYTHONDONTWRITEBYTECODE="1",
        R9_CACHE_ROOT=str(cache),
    )
    for name, sub in (
        ("TORCHINDUCTOR_CACHE_DIR", "inductor"),
        ("TRITON_CACHE_DIR", "triton"),
        ("TMPDIR", "tmp"),
        ("XDG_CACHE_HOME", "cache"),
    ):
        path = cache / sub
        path.mkdir(parents=True, exist_ok=True)
        env[name] = str(path)
    env.setdefault("HF_HOME", "/workspace/hf_cache")
    env.setdefault("OMP_NUM_THREADS", "2")
    env.setdefault("MKL_NUM_THREADS", "2")
    return env


def launch(name, cmd, env=None):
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


def run_base_v7(telemetry_box):
    started = time.monotonic()
    jobs = [("Base-Guard-v7-N1-T4", "n1", 0), ("Base-Guard-v7-Bo4-T4", "bo4", 1)]
    children = {}
    states = {}
    for name, mode, gpu in jobs:
        if (RUNS / name / "summary.json").exists():
            res = read(RUNS / name / "summary.json")
            states[name] = dict(gpu=gpu, status=res["status"], flacs=res["flacs"], reused=True)
            continue
        cmd = [sys.executable, str(HERE / "r9_eval_base_v7.py"), "--mode", mode]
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
                        states[name].update(status=res["status"], flacs=res["flacs"], finished=utc())
                    else:
                        states[name].update(status="failed", exit_code=code, finished=utc())
            gpus = sample_gpus(telemetry_box)
            for name in states:
                p = RUNS / name / "progress.json"
                if states[name]["status"] == "running" and p.exists():
                    try:
                        snap = read(p)
                        states[name].update({kk: vv for kk, vv in snap.items() if kk not in ("status", "gpu", "pid")})
                    except (OSError, ValueError):
                        pass
            save(
                OUT / "status.json",
                dict(
                    status="running" if children else ("ok" if all(s["status"] == "ok" for s in states.values()) else "partial"),
                    phase="base_v7",
                    utc=utc(),
                    elapsed_s=time.monotonic() - started,
                    gpus=gpus,
                    workers=states,
                ),
            )
            if children:
                time.sleep(INTERVAL)
    except BaseException:
        stop_workers(children)
        raise
    if any(s["status"] == "failed" for s in states.values()):
        raise RuntimeError(f"base_v7 failed: {states}")
    return states


def run_data(args, telemetry_box):
    started = time.monotonic()
    if not (SHARDS / "catalog_summary.json").exists():
        cmd = [
            sys.executable, str(HERE / "r9_gen_data.py"), "prepare_catalog",
            "--nat-jobs", str(args.nat_jobs),
            "--bo-jobs", str(args.bo_jobs),
            "--num-shards", "4",
        ]
        save(OUT / "status.json", dict(status="preparing", phase="data", utc=utc(), elapsed_s=0.0))
        subprocess.run(cmd, check=True)
    children = {}
    states = {f"shard_{k}": dict(gpu=k, status="queued") for k in range(4)}
    for k in range(4):
        cmd = [sys.executable, str(HERE / "r9_gen_data.py"), "shard", "--shard-id", str(k), "--num-shards", "4"]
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
            gpus = sample_gpus(telemetry_box)
            for k in range(4):
                p = SHARDS / f"shard_{k}_progress.json"
                if p.exists():
                    try:
                        snap = read(p)
                        states[f"shard_{k}"].update({kk: vv for kk, vv in snap.items() if kk != "status"})
                    except (OSError, ValueError):
                        pass
            status = "running" if children else ("ok" if all(s["status"] == "ok" for s in states.values()) else "failed")
            save(
                OUT / "status.json",
                dict(
                    status=status,
                    phase="data",
                    utc=utc(),
                    elapsed_s=time.monotonic() - started,
                    gpus=gpus,
                    workers=states,
                ),
            )
            if children:
                time.sleep(INTERVAL)
    except BaseException:
        stop_workers(children)
        raise
    if any(s["status"] != "ok" for s in states.values()):
        raise RuntimeError(f"data shards failed: {states}")
    save(OUT / "status.json", dict(status="preparing", phase="build_v9", utc=utc(), elapsed_s=time.monotonic() - started))
    subprocess.run([sys.executable, str(HERE / "r9_build_data.py"), "--num-shards", "4"], check=True)
    return read(CLEAN_V9 / "data_summary.json")


def arm_command(arm):
    cfg = ARMS[arm]
    folder = str(RUNS / arm)
    shared = ["--data-dir", str(CLEAN_V9)]
    train = [
        sys.executable, str(HERE / "r9_train_lora.py"),
        "--run-name", arm, "--out-dir", folder, *shared,
        "--epochs", str(cfg["epochs"]), "--save-every-epoch",
    ]
    for k, v in cfg.items():
        if k in ("gpu", "epochs"):
            continue
        train.extend(["--" + k.replace("_", "-"), str(v)])
    evaluate = [sys.executable, str(HERE / "r9_eval_run.py"), "--arm-name", arm, "--run-dir", folder, *shared]
    if (RUNS / arm / "summary.json").exists():
        return None
    if (RUNS / arm / "training.json").exists() and read(RUNS / arm / "training.json").get("finished"):
        return evaluate
    return ["bash", "-c", shlex.join(train) + " && exec " + shlex.join(evaluate)]


def run_train_eval(data_summary, telemetry_box):
    started = time.monotonic()
    all_trained = all(
        (RUNS / name / "summary.json").exists()
        or ((RUNS / name / "training.json").exists() and read(RUNS / name / "training.json").get("finished"))
        for name in ARMS
    )
    if not all_trained:
        save(OUT / "status.json", dict(status="preparing", phase="parity", utc=utc(), data=data_summary))
        subprocess.run(
            [
                sys.executable, str(HERE / "r9_train_lora.py"),
                "--parity-check", "--data-dir", str(CLEAN_V9),
                "--start-layer", "16", "--target-scope", "attn",
                "--rank", "8", "--alpha", "16", "--beta", "0.10",
            ],
            env=worker_env(0),
            check=True,
        )
    children = {}
    states = {name: dict(gpu=cfg["gpu"], status="queued") for name, cfg in ARMS.items()}
    for name, cfg in ARMS.items():
        cmd = arm_command(name)
        if cmd is None:
            res = read(RUNS / name / "summary.json")
            states[name].update(status=res["status"], best_epoch=res["best_epoch"], flacs=res["flacs"], reused=True)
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
                        states[name].update(status=res["status"], best_epoch=res["best_epoch"], flacs=res["flacs"])
                    else:
                        states[name].update(status="failed", error=f"exit {code}")
            gpus = sample_gpus(telemetry_box)
            for name in ARMS:
                p = RUNS / name / "progress.json"
                if states[name]["status"] == "running" and p.exists():
                    try:
                        snap = read(p)
                        states[name].update({kk: vv for kk, vv in snap.items() if kk not in ("status", "gpu", "pid")})
                    except (OSError, ValueError):
                        pass
            if children:
                status = "running"
            else:
                st_set = {s["status"] for s in states.values()}
                status = "ok" if st_set == {"ok"} else ("partial" if st_set & {"ok", "partial"} else "failed")
            save(
                OUT / "status.json",
                dict(
                    status=status,
                    phase="train_eval",
                    utc=utc(),
                    elapsed_s=time.monotonic() - started,
                    gpus=gpus,
                    workers=states,
                    data=data_summary,
                ),
            )
            if children:
                time.sleep(INTERVAL)
    except BaseException:
        stop_workers(children)
        raise
    return status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("base_v7", "data", "train_eval", "all"), default="all")
    parser.add_argument("--nat-jobs", type=int, default=1100)
    parser.add_argument("--bo-jobs", type=int, default=1200)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    telemetry_box = [None]
    with open(f"/tmp/yue2-r9-pipeline-{os.getuid()}.lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        signal.signal(signal.SIGTERM, signal.default_int_handler)
        try:
            data_summary = None
            if args.phase in ("base_v7", "all"):
                run_base_v7(telemetry_box)
            if args.phase in ("data", "all"):
                if not (CLEAN_V9 / "data_summary.json").exists():
                    data_summary = run_data(args, telemetry_box)
                else:
                    data_summary = read(CLEAN_V9 / "data_summary.json")
            if args.phase in ("train_eval", "all"):
                data_summary = data_summary or read(CLEAN_V9 / "data_summary.json")
                final_status = run_train_eval(data_summary, telemetry_box)
                return int(final_status != "ok")
            return 0
        except BaseException as exc:
            save(OUT / "status.json", dict(status="failed", phase=args.phase, utc=utc(), error=repr(exc)))
            raise


if __name__ == "__main__":
    sys.exit(main())
