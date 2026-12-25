"""R7 4-GPU parallel supervisor for unclocked ultra-gold distillation."""
import argparse
import fcntl
import os
import shlex
import signal
import subprocess
import sys
import time
from pathlib import Path

from r7_common import CLEAN_V7, HERE, OUT, RUNS, read, save, utc
from r5_common import gpu_uuids
from r5_data_pipeline import Telemetry, stop_workers

STAGGER = 5
INTERVAL = 10

ARMS = {
    "R7-A": dict(gpu=0, start_layer=0, target_scope="attn", rank=8, alpha=16, lr=6e-5,
                 weights="1.0,2.5,4.0,6.0", beta=.08, replay_ce_weight=0., epochs=4),
    "R7-B": dict(gpu=1, start_layer=0, target_scope="attn", rank=16, alpha=32, lr=5e-5,
                 weights="1.0,2.5,4.0,6.0", beta=.05, replay_ce_weight=0., epochs=4),
    "R7-C": dict(gpu=2, start_layer=0, target_scope="attn", rank=8, alpha=16, lr=4e-5,
                 weights="1.0,2.5,4.0,6.0", beta=0., replay_ce_weight=.35, epochs=4),
    "R7-D": dict(gpu=3, start_layer=0, target_scope="full", rank=4, alpha=8, lr=4e-5,
                 weights="1.0,2.5,4.0,6.0", beta=.10, replay_ce_weight=0., epochs=4),
}


def commands(arm):
    cfg = ARMS[arm]
    epochs = cfg["epochs"]
    folder = str(RUNS / arm)
    shared = ["--data-dir", str(CLEAN_V7)]
    train = [sys.executable, str(HERE / "r7_train_lora.py"), "--run-name", arm,
             "--out-dir", folder, *shared, "--epochs", str(epochs), "--save-every-epoch"]
    for k, v in cfg.items():
        if k in ("gpu", "epochs"):
            continue
        train.extend(["--" + k.replace("_", "-"), str(v)])
    evaluate = [sys.executable, str(HERE / "r7_eval_run.py"), "--arm-name", arm,
                "--run-dir", folder, *shared]
    return train, evaluate


def worker_env(gpu, root=OUT):
    cache = Path(root) / "cache" / f"gpu{gpu}"
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), CUDA_DEVICE_ORDER="PCI_BUS_ID",
               PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1", R7_CACHE_ROOT=str(cache))
    for name, sub in (("TORCHINDUCTOR_CACHE_DIR", "inductor"), ("TRITON_CACHE_DIR", "triton"),
                      ("TMPDIR", "tmp"), ("XDG_CACHE_HOME", "cache")):
        path = cache / sub
        path.mkdir(parents=True, exist_ok=True)
        env[name] = str(path)
    env.setdefault("HF_HOME", "/workspace/hf_cache")
    env.setdefault("OMP_NUM_THREADS", "2")
    env.setdefault("MKL_NUM_THREADS", "2")
    return env


def final_status(states):
    statuses = {s["status"] for s in states.values()}
    if statuses == {"ok"}:
        return "ok"
    return "partial" if statuses & {"ok", "partial"} else "failed"


def arm_command(arm):
    cfg = ARMS[arm]
    epochs = cfg["epochs"]
    train, evaluate = commands(arm)
    folder = RUNS / arm
    training = folder / "training.json"
    if training.exists():
        meta = read(training)
        expected = {k: v for k, v in cfg.items() if k not in ("gpu", "lr", "weights", "epochs")}
        expected.update(run_name=arm, learning_rate=cfg["lr"], data_dir=str(CLEAN_V7),
                        epochs=epochs, unclocked=True,
                        weights=list(map(float, cfg["weights"].split(","))))
        if not meta.get("finished") or any(meta.get(k) != v for k, v in expected.items()):
            raise ValueError(f"unfinished or incompatible training in {folder}")
        if (folder / "summary.json").exists():
            return None
        for epoch in range(1, epochs + 1):
            for name in ("adapter_config.json", "adapter_model.safetensors"):
                if not (folder / "checkpoints" / f"epoch{epoch}" / name).stat().st_size:
                    raise ValueError(f"empty {name} at epoch {epoch}")
        return evaluate
    if any((folder / f).exists() for f in ("train_trace.jsonl", "checkpoints", "summary.json")):
        raise FileExistsError(f"incomplete run in {folder}")
    return ["bash", "-c", shlex.join(train) + " && exec " + shlex.join(evaluate)]


def launch(name, cmd, env=None):
    path = OUT / "logs" / f"{name}.log"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as log:
        print(utc(), shlex.join(cmd), file=log, flush=True)
        return subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env,
                                start_new_session=True)


def arm_result(arm):
    result = read(RUNS / arm / "summary.json")
    if result["arm_name"] != arm or result["status"] not in ("ok", "partial"):
        raise ValueError(f"invalid evaluation result for {arm}")
    return {k: result[k] for k in ("status", "best_epoch", "flacs", "val_kl_music")}


class Supervisor:
    def __init__(self):
        self.started = time.monotonic()
        self.telemetry = None
        self.states = {}
        self.children = {}
        self.data = {}

    def publish(self, status="running", **extra):
        warnings = []
        try:
            if self.telemetry is None:
                self.telemetry = Telemetry(gpu_uuids())
            gpus = self.telemetry.sample()
        except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
            self.telemetry = None
            gpus = []
            warnings.append(f"GPU telemetry unavailable: {exc}")
        etas = []
        for name, state in self.states.items():
            gpu = state["gpu"]
            if state["status"] == "running":
                path = RUNS / name / "progress.json"
                if path.exists():
                    try:
                        snapshot = read(path)
                        state.update({k: v for k, v in snapshot.items() if k not in ("status", "gpu", "pid")})
                    except (OSError, ValueError, KeyError) as exc:
                        warnings.append(f"{name} progress unavailable: {exc}")
                if gpu >= len(gpus):
                    warnings.append(f"{name} missing GPU {gpu}")
                elif gpus[gpu]["avg60"] < 40 and gpus[gpu]["low_s"] >= 60:
                    warnings.append(f"{name} GPU {gpu} rolling utilization below 40%")
                if state.get("eta_s") is not None:
                    etas.append(state["eta_s"])
        save(OUT / "status.json", dict(
            status=status, phase="train_eval", operation="train_eval", utc=utc(),
            gpus=gpus, workers=self.states, elapsed_s=time.monotonic() - self.started,
            eta_s=max(etas, default=None), warnings=warnings, data=self.data, **extra,
        ))

    def start(self, name):
        state = self.states[name]
        cmd = arm_command(name)
        if cmd is None:
            state.update(arm_result(name), reused=True)
            return
        child = launch(name, cmd, worker_env(state["gpu"]))
        self.children[name] = child
        state.update(status="running", pid=child.pid, started=utc())

    def collect(self):
        for name, child in list(self.children.items()):
            code = child.poll()
            if code is None:
                continue
            del self.children[name]
            state = self.states[name]
            state.update(exit_code=code, finished=utc())
            try:
                path = RUNS / name / "progress.json"
                if path.exists():
                    snapshot = read(path)
                    state.update({k: v for k, v in snapshot.items() if k not in ("status", "gpu", "pid")})
                if code:
                    raise RuntimeError(f"exit {code}, see {OUT / 'logs' / name}.log")
                state.update(arm_result(name))
            except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
                state.update(status="failed", error=str(exc))

    def run(self, only_arms):
        self.data = read(CLEAN_V7 / "data_summary.json")
        if (not self.data["zero_leakage"] or self.data["identity_overlap"]
                or self.data["roundtrip_rate"] != 1. or not self.data["train"]):
            raise ValueError("unsafe R7 training data")
        assignments = {name: ARMS[name]["gpu"] for name in only_arms}
        self.states = {name: dict(gpu=gpu, status="queued") for name, gpu in assignments.items()}
        queue = list(assignments)
        next_launch = next_publish = 0.
        while queue or self.children:
            self.collect()
            now = time.monotonic()
            if queue and now >= next_launch:
                name = queue.pop(0)
                try:
                    self.start(name)
                except (OSError, ValueError, KeyError, TypeError) as exc:
                    self.states[name].update(status="failed", error=str(exc))
                next_launch = now + STAGGER
            if now >= next_publish:
                self.publish()
                next_publish = now + INTERVAL
            if queue or self.children:
                due = min(next_launch, next_publish) if queue else next_publish
                time.sleep(max(0., due - time.monotonic()))
        status = final_status(self.states)
        self.publish(status)
        return int(status != "ok")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only-arms", nargs="+")
    args = parser.parse_args(argv)
    names = [s.strip() for item in (args.only_arms or list(ARMS)) for s in item.split(",")]
    names = [f"R7-{s}" if len(s) == 1 else s for s in names]
    if len(set(names)) != len(names) or not set(names) <= ARMS.keys():
        parser.error("choose distinct arms from " + ", ".join(ARMS))
    args.only_arms = names
    return args


def main():
    args = parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    with open(f"/tmp/yue2-r7-pipeline-{os.getuid()}.lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        signal.signal(signal.SIGTERM, signal.default_int_handler)
        supervisor = Supervisor()
        try:
            return supervisor.run(args.only_arms)
        except BaseException as exc:
            stop_workers(supervisor.children)
            supervisor.publish("failed", error=repr(exc))
            raise


if __name__ == "__main__":
    sys.exit(main())
