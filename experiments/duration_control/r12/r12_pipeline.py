"""R12 4-GPU synchronized pipeline: Preflight -> Phase 1 (R11-E) -> Phase 2 (R12-A..D) -> Phase 3 (Top-2 Flex-Bo4)."""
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

import r12_common  # noqa: F401
from r12_common import CLEAN_V11, HERE, OUT, R11_E_CKPTS, RUNS, read, save, utc
from r5_common import gpu_uuids
from r5_data_pipeline import Telemetry, stop_workers

STAGGER = 5
INTERVAL = 15

PHASE1_JOBS = [
    ("R11-E-ep2-v9Fixed-N1-T4", ["r11e_eval", "--ckpt", str(R11_E_CKPTS / "epoch2"), "--eval-kind", "v9_fixed_n1"], 0),
    ("R11-E-ep5-v9Fixed-N1-T4", ["r11e_eval", "--ckpt", str(R11_E_CKPTS / "epoch5"), "--eval-kind", "v9_fixed_n1"], 1),
    ("R11-E-ep2-v9Flex-N1-T4",  ["r11e_eval", "--ckpt", str(R11_E_CKPTS / "epoch2"), "--eval-kind", "v9_flex_n1"],  2),
    ("Base-Guard-v9Flex-N1-T4", ["base_flex_n1"], 3),
]

R12_ARMS = {
    "R12-A": dict(gpu=0, start_layer=0,  target_scope="full", rank=16, alpha=32, lr=2.0e-4, beta=0.15, weights="1.0,3.0,5.0,6.0", epochs=5),
    "R12-B": dict(gpu=1, start_layer=0,  target_scope="attn", rank=16, alpha=32, lr=3.0e-4, beta=0.15, weights="1.0,3.0,5.0,6.0", epochs=5),
    "R12-C": dict(gpu=2, start_layer=12, target_scope="attn", rank=16, alpha=32, lr=3.5e-4, beta=0.15, weights="1.0,3.0,5.0,6.0", epochs=5),
    "R12-D": dict(gpu=3, start_layer=8,  target_scope="full", rank=8,  alpha=16, lr=2.0e-4, beta=0.30, weights="1.0,3.0,5.0,6.0", epochs=5),
}


def rank_r12_winners(arm_summaries: dict[str, dict], top_k: int = 2) -> list[tuple[str, str]]:
    """Select top-K `(arm_name, best_epoch)` winners cleanly by product KPIs then T1 direct control."""
    candidates = []
    for arm, res in arm_summaries.items():
        best_epoch = res.get("best_epoch")
        if not best_epoch or res.get("status") not in ("ok", "partial"):
            continue
        prod = res.get("product") or {}
        t1_mae = res.get("t1_MAE_s")
        t1_mae_v = float(t1_mae) if t1_mae is not None else 999.0
        t1_slope = float(res.get("t1_slope") or -1.0)
        t1_valid = int(res.get("t1_valid") or 0)
        key = (
            float(prod.get("effective_pass_rate") or 0.0),
            float(prod.get("natural_end_rate") or 0.0),
            float(prod.get("lyric_complete_rate") or 0.0) + float(prod.get("no_excess_repeat_rate") or 0.0),
            int(t1_valid >= 22),
            -t1_mae_v,
            t1_slope,
        )
        candidates.append((key, arm, best_epoch))
    candidates.sort(key=lambda x: x[0], reverse=True)
    return [(arm, ep) for _, arm, ep in candidates[:top_k]]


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


def run_preflight():
    save(OUT / "status.json", dict(status="preparing", phase="preflight", utc=utc()))
    env0 = worker_env(0)
    cmds = [
        [sys.executable, str(HERE / "r12_train_lora.py"), "--verify-val-roundtrip", "--data-dir", str(CLEAN_V11)],
        [
            sys.executable, str(HERE / "r12_train_lora.py"), "--parity-check", "--clocked",
            "--data-dir", str(CLEAN_V11), "--start-layer", "0", "--target-scope", "full",
            "--rank", "16", "--alpha", "32", "--beta", "0.15",
        ],
        [
            sys.executable, str(HERE / "r12_train_lora.py"), "--parity-check", "--clocked",
            "--data-dir", str(CLEAN_V11), "--start-layer", "0", "--target-scope", "attn",
            "--rank", "16", "--alpha", "32", "--beta", "0.15",
        ],
        [
            sys.executable, str(HERE / "r12_train_lora.py"), "--parity-check", "--clocked",
            "--data-dir", str(CLEAN_V11), "--start-layer", "8", "--target-scope", "full",
            "--rank", "8", "--alpha", "16", "--beta", "0.30",
        ],
    ]
    receipts = []
    for cmd in cmds:
        print(utc(), "PREFLIGHT", shlex.join(cmd), flush=True)
        proc = subprocess.run(cmd, env=env0, capture_output=True, text=True, check=True)
        last = (proc.stdout or "").strip().splitlines()[-1] if (proc.stdout or "").strip() else "{}"
        print(utc(), "PREFLIGHT_OK", last, flush=True)
        receipts.append(last)
    save(OUT / "preflight_done.json", dict(utc=utc(), receipts=receipts))


def run_phase1(box):
    started = time.monotonic()
    children = {}
    states = {}
    for name, extra_args, gpu in PHASE1_JOBS:
        out_dir = RUNS / name
        if (out_dir / "summary.json").exists():
            res = read(out_dir / "summary.json")
            states[name] = dict(gpu=gpu, status=res["status"], flacs=res["flacs"], t1_valid=res.get("t1_valid"), t1_MAE_s=res.get("t1_MAE_s"), t1_slope=res.get("t1_slope"), product=res.get("product"), reused=True)
            continue
        cmd = [
            sys.executable, str(HERE / "r12_eval.py"), *extra_args,
            "--arm-name", name, "--out-dir", str(out_dir),
        ]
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
                        states[name].update(
                            status=res["status"], flacs=res["flacs"], product=res.get("product"),
                            product_flex=res.get("product_flex"), t1_valid=res.get("t1_valid"),
                            t1_MAE_s=res.get("t1_MAE_s"), t1_slope=res.get("t1_slope"), finished=utc(),
                        )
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
            save(OUT / "status.json", dict(status="running", phase="phase1_r11e", utc=utc(), elapsed_s=time.monotonic() - started, gpus=gpus, workers=states))
            if children:
                time.sleep(INTERVAL)
    except BaseException:
        stop_workers(children)
        raise
    save(OUT / "phase1_r11e_done.json", dict(utc=utc(), workers=states))
    if any(s["status"] == "failed" for s in states.values()):
        raise RuntimeError(f"phase1 failed: {states}")
    return states


def r12_arm_cmd(arm: str):
    cfg = R12_ARMS[arm]
    folder = str(RUNS / arm)
    if (RUNS / arm / "summary.json").exists():
        return None
    train = [
        sys.executable, str(HERE / "r12_train_lora.py"),
        "--run-name", arm, "--out-dir", folder, "--data-dir", str(CLEAN_V11),
        "--epochs", str(cfg["epochs"]), "--save-every-epoch", "--clocked",
        "--start-layer", str(cfg["start_layer"]), "--target-scope", cfg["target_scope"],
        "--rank", str(cfg["rank"]), "--alpha", str(cfg["alpha"]),
        "--lr", str(cfg["lr"]), "--beta", str(cfg["beta"]), "--weights", cfg["weights"],
    ]
    ev_cmd = [
        sys.executable, str(HERE / "r12_eval.py"), "r12_arm",
        "--arm-name", arm, "--run-dir", folder, "--data-dir", str(CLEAN_V11),
    ]
    if (RUNS / arm / "training.json").exists() and read(RUNS / arm / "training.json").get("finished"):
        return ev_cmd
    return ["bash", "-c", shlex.join(train) + " && exec " + shlex.join(ev_cmd)]


def run_phase2(box):
    started = time.monotonic()
    children = {}
    states = {name: dict(gpu=cfg["gpu"], status="queued") for name, cfg in R12_ARMS.items()}
    summaries = {}
    for name, cfg in R12_ARMS.items():
        cmd = r12_arm_cmd(name)
        if cmd is None:
            res = read(RUNS / name / "summary.json")
            summaries[name] = res
            states[name].update(
                status=res["status"], best_epoch=res.get("best_epoch"), flacs=res.get("flacs"),
                product=res.get("product"), t1_valid=res.get("t1_valid"), t1_MAE_s=res.get("t1_MAE_s"),
                t1_slope=res.get("t1_slope"), reused=True,
            )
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
                        summaries[name] = res
                        states[name].update(
                            status=res["status"], best_epoch=res.get("best_epoch"), flacs=res.get("flacs"),
                            product=res.get("product"), t1_valid=res.get("t1_valid"),
                            t1_MAE_s=res.get("t1_MAE_s"), t1_slope=res.get("t1_slope"),
                        )
                    else:
                        states[name].update(status="failed", error=f"exit {code}")
            gpus = sample_gpus(box)
            for name in R12_ARMS:
                p = RUNS / name / "progress.json"
                if states[name]["status"] == "running" and p.exists():
                    try:
                        snap = read(p)
                        states[name].update({kk: vv for kk, vv in snap.items() if kk not in ("status", "gpu", "pid")})
                    except (OSError, ValueError):
                        pass
            save(OUT / "status.json", dict(status="running", phase="phase2_r12", utc=utc(), elapsed_s=time.monotonic() - started, gpus=gpus, workers=states))
            if children:
                time.sleep(INTERVAL)
    except BaseException:
        stop_workers(children)
        raise
    save(OUT / "phase2_r12_done.json", dict(utc=utc(), workers=states))
    if not summaries:
        raise RuntimeError(f"phase2 produced zero valid arms: {states}")
    return summaries, states


def run_phase3(phase2_summaries: dict[str, dict], box):
    started = time.monotonic()
    winners = rank_r12_winners(phase2_summaries, top_k=2)
    jobs = []
    if len(winners) >= 1:
        w1_arm, w1_ep = winners[0]
        w1_ckpt = RUNS / w1_arm / "checkpoints" / w1_ep
        jobs.append((f"{w1_arm}-v12Flex-N1-T4", ["r12_flex", "--ckpt", str(w1_ckpt), "--n-draws", "1"], 0, w1_arm, w1_ep))
    if len(winners) >= 2:
        w2_arm, w2_ep = winners[1]
        w2_ckpt = RUNS / w2_arm / "checkpoints" / w2_ep
        jobs.append((f"{w2_arm}-v12Flex-N1-T4", ["r12_flex", "--ckpt", str(w2_ckpt), "--n-draws", "1"], 1, w2_arm, w2_ep))
    if len(winners) >= 1:
        w1_arm, w1_ep = winners[0]
        w1_ckpt = RUNS / w1_arm / "checkpoints" / w1_ep
        jobs.append((f"{w1_arm}-v12Flex-Bo4-T4", ["r12_flex", "--ckpt", str(w1_ckpt), "--n-draws", "4"], 2, w1_arm, w1_ep))
    jobs.append(("R11-E-ep2-v9Flex-Bo4-T4", ["r11e_eval", "--ckpt", str(R11_E_CKPTS / "epoch2"), "--eval-kind", "v9_flex_bo4"], 3, "R11-E", "epoch2"))

    children = {}
    states = {}
    for name, extra_args, gpu, parent_arm, parent_ep in jobs:
        out_dir = RUNS / name
        if (out_dir / "summary.json").exists():
            res = read(out_dir / "summary.json")
            states[name] = dict(gpu=gpu, status=res["status"], flacs=res["flacs"], product=res.get("product"), product_flex=res.get("product_flex"), reused=True)
            continue
        cmd = [
            sys.executable, str(HERE / "r12_eval.py"), *extra_args,
            "--arm-name", name, "--out-dir", str(out_dir),
        ]
        children[name] = launch(name, cmd, worker_env(gpu))
        states[name] = dict(gpu=gpu, status="running", pid=children[name].pid, started=utc(), parent_arm=parent_arm, parent_epoch=parent_ep)
        time.sleep(STAGGER)
    try:
        while children:
            for name, child in list(children.items()):
                code = child.poll()
                if code is not None:
                    del children[name]
                    if code == 0 and (RUNS / name / "summary.json").exists():
                        res = read(RUNS / name / "summary.json")
                        states[name].update(
                            status=res["status"], flacs=res["flacs"], product=res.get("product"),
                            product_flex=res.get("product_flex"), finished=utc(),
                        )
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
            save(OUT / "status.json", dict(status="running", phase="phase3_flex", utc=utc(), elapsed_s=time.monotonic() - started, gpus=gpus, workers=states, winners=winners))
            if children:
                time.sleep(INTERVAL)
    except BaseException:
        stop_workers(children)
        raise
    save(OUT / "phase3_flex_done.json", dict(utc=utc(), winners=winners, workers=states))
    sset = {s["status"] for s in states.values()}
    return ("complete" if sset <= {"ok"} else ("partial" if sset & {"ok", "partial"} else "failed")), states, winners


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phase", choices=("preflight", "phase1", "phase2", "phase3", "all"), default="all")
    args = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    box = [None]
    with open(f"/tmp/yue2-r12-pipeline-{os.getuid()}.lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        signal.signal(signal.SIGTERM, signal.default_int_handler)
        try:
            if args.phase in ("preflight", "all"):
                run_preflight()
            p1_states = None
            if args.phase in ("phase1", "all"):
                p1_states = run_phase1(box)
            p2_summaries, p2_states = {}, None
            if args.phase in ("phase2", "all"):
                p2_summaries, p2_states = run_phase2(box)
            elif args.phase == "phase3":
                for arm in R12_ARMS:
                    sp = RUNS / arm / "summary.json"
                    if sp.exists():
                        p2_summaries[arm] = read(sp)
            final, p3_states, winners = "complete", None, []
            if args.phase in ("phase3", "all"):
                final, p3_states, winners = run_phase3(p2_summaries, box)
            save(
                OUT / "status.json",
                dict(
                    status=final,
                    phase="done",
                    utc=utc(),
                    winners=winners,
                    phase1=p1_states,
                    phase2=p2_states,
                    phase3=p3_states,
                ),
            )
            return int(final not in ("complete", "ok"))
        except BaseException as exc:
            save(OUT / "status.json", dict(status="failed", phase=args.phase, utc=utc(), error=repr(exc)))
            raise


if __name__ == "__main__":
    sys.exit(main())
