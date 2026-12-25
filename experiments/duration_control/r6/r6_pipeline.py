"""R6 data and train/eval supervisor. One independently isolated worker per GPU."""
import argparse
import fcntl
import os
import shlex
import signal
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

from r6_common import DATA, HERE, OUT, RUNS, read, save, utc
from r5_common import gpu_uuids
from r5_data_pipeline import Telemetry, stop_workers

N_SHARDS = 4
SHARDS = DATA / "shards"
CLEAN_BO = DATA / "clean_bo6"
STAGGER = 5
INTERVAL = 10
DATA_CMD = [sys.executable, str(HERE / "r6_gen_bo_data.py")]

DEFAULT_ARMS = ("R6.1-A", "R6.1-B", "R6.1-C", "R6.1-D")

ARMS = {
    "R6-A": dict(gpu=0, start_layer=16, target_scope="attn", rank=8, alpha=16, lr=4e-5,
                 weights="0.0,1.5,4.0,8.0", beta=.25, replay_ce_weight=0., epochs=3, unclocked=False),
    "R6-B": dict(gpu=1, start_layer=16, target_scope="attn", rank=8, alpha=16, lr=4e-5,
                 weights="0.15,1.5,4.0,8.0", beta=.25, replay_ce_weight=0., epochs=3, unclocked=False),
    "R6-C": dict(gpu=2, start_layer=20, target_scope="attn", rank=4, alpha=8, lr=6e-5,
                 weights="0.15,1.5,4.0,8.0", beta=.25, replay_ce_weight=0., epochs=3, unclocked=False),
    "R6-D": dict(gpu=3, start_layer=16, target_scope="attn", rank=8, alpha=16, lr=3e-5,
                 weights="0.25,1.5,4.0,8.0", beta=0., replay_ce_weight=.25, epochs=3, unclocked=False),
    "R6.1-A": dict(gpu=0, start_layer=0, target_scope="attn", rank=8, alpha=16, lr=5e-5,
                   weights="0.15,2.0,4.0,8.0", beta=.20, replay_ce_weight=0., epochs=4, unclocked=False),
    "R6.1-B": dict(gpu=1, start_layer=16, target_scope="full", rank=8, alpha=16, lr=5e-5,
                   weights="0.15,2.0,4.0,8.0", beta=.20, replay_ce_weight=0., epochs=4, unclocked=False),
    "R6.1-C": dict(gpu=2, start_layer=0, target_scope="attn", rank=4, alpha=8, lr=6e-5,
                   weights="0.15,2.0,4.0,8.0", beta=.10, replay_ce_weight=0., epochs=4, unclocked=False),
    "R6.1-D": dict(gpu=3, start_layer=16, target_scope="attn", rank=8, alpha=16, lr=4e-5,
                   weights="0.50,2.0,4.0,8.0", beta=.20, replay_ce_weight=0., epochs=4, unclocked=True),
}


def commands(arm):
    cfg = ARMS[arm]
    epochs = cfg.get("epochs", 3)
    unclocked = cfg.get("unclocked", False)
    folder = str(RUNS / arm)
    shared = ["--data-dir", str(CLEAN_BO)]
    train = [sys.executable, str(HERE / "r6_train_lora.py"), "--run-name", arm,
             "--out-dir", folder, *shared, "--epochs", str(epochs), "--save-every-epoch"]
    for k, v in cfg.items():
        if k in ("gpu", "epochs", "unclocked"):
            continue
        train.extend(["--" + k.replace("_", "-"), str(v)])
    if unclocked:
        train.append("--unclocked")
    evaluate = [sys.executable, str(HERE / "r6_eval_run.py"), "--arm-name", arm,
                "--run-dir", folder, *shared]
    if unclocked:
        evaluate.append("--unclocked")
    return train, evaluate


def worker_env(gpu, root=OUT):
    cache = Path(root) / "cache" / f"gpu{gpu}"
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), CUDA_DEVICE_ORDER="PCI_BUS_ID",
               PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1", R6_CACHE_ROOT=str(cache))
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
    """Reuse a finished train for eval recovery. Never overwrite a partial training run."""
    cfg = ARMS[arm]
    epochs = cfg.get("epochs", 3)
    train, evaluate = commands(arm)
    folder = RUNS / arm
    training = folder / "training.json"
    if training.exists():
        meta = read(training)
        expected = {k: v for k, v in cfg.items() if k not in ("gpu", "lr", "weights", "epochs", "unclocked")}
        expected.update(run_name=arm, learning_rate=cfg["lr"], data_dir=str(CLEAN_BO),
                        epochs=epochs, unclocked=cfg.get("unclocked", False),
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
        self.phase = "data"
        self.operation = "prepare_catalog"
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
        accepted, done = Counter(), Counter()
        etas = []
        for name, state in self.states.items():
            gpu = state["gpu"]
            if state["status"] == "running":
                path = self.progress_path(name)
                if path.exists():
                    try:
                        self.progress(name)
                    except (OSError, ValueError, KeyError) as exc:
                        warnings.append(f"{name} progress unavailable: {exc}")
                if gpu >= len(gpus):
                    warnings.append(f"{name} missing GPU {gpu}")
                elif gpus[gpu]["avg60"] < 40 and gpus[gpu]["low_s"] >= 60:
                    warnings.append(f"{name} GPU {gpu} rolling utilization below 40%")
                if state.get("eta_s") is not None:
                    etas.append(state["eta_s"])
            accepted.update(state.get("per_bucket_accepted", {}))
            done.update(state.get("per_bucket_done", {}))
        save(OUT / "status.json", dict(status=status, phase=self.phase, operation=self.operation,
                                       utc=utc(), gpus=gpus, workers=self.states,
                                       elapsed_s=time.monotonic() - self.started,
                                       per_bucket_accepted=accepted, per_bucket_done=done,
                                       eta_s=max(etas, default=None), warnings=warnings,
                                       data=self.data, **extra))

    def progress_path(self, name):
        if self.phase == "data":
            return SHARDS / f"{name}_progress.json"
        return RUNS / name / "progress.json"

    def progress(self, name):
        state = self.states[name]
        snapshot = read(self.progress_path(name))
        # Keep worker lifecycle distinct from the atomic progress snapshot.
        state.update({k: v for k, v in snapshot.items() if k not in ("status", "gpu", "pid")})
        return snapshot

    def single(self, operation, *options):
        self.operation = operation
        child = launch(operation, [*DATA_CMD, operation, *options])
        self.children[operation] = child
        while True:
            self.publish()
            try:
                code = child.wait(timeout=INTERVAL)
                break
            except subprocess.TimeoutExpired:
                continue
        del self.children[operation]
        if code:
            raise RuntimeError(f"{operation} exited {code}, see {OUT / 'logs' / operation}.log")

    def start(self, name):
        state = self.states[name]
        gpu = state["gpu"]
        if self.phase == "data":
            cmd = [*DATA_CMD, "shard", "--shard-id", str(gpu), "--num-shards", str(N_SHARDS),
                   "--data-dir", str(SHARDS), "--batch-jobs", "4"]
        else:
            cmd = arm_command(name)
            if cmd is None:
                state.update(arm_result(name), reused=True)
                return
        child = launch(name, cmd, worker_env(gpu))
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
                if self.progress_path(name).exists():
                    self.progress(name)
                if code:
                    raise RuntimeError(f"exit {code}, see {OUT / 'logs' / name}.log")
                if self.phase == "data":
                    if (state["done_jobs"] != state["total_jobs"] or
                            state["accepted"] + state["rejected"] != state["done_jobs"]):
                        raise ValueError("incomplete shard")
                    state["status"] = "ok"
                else:
                    state.update(arm_result(name))
            except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
                state.update(status="failed", error=str(exc))

    def parallel(self, assignments):
        self.operation = "data_bo" if self.phase == "data" else "train_eval"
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
        return final_status(self.states)

    def run(self, args):
        if not args.skip_data:
            catalog = SHARDS / "catalog_summary.json"
            if not catalog.exists():
                self.single("prepare_catalog", "--out-dir", str(SHARDS), "--num-shards", str(N_SHARDS))
            info = read(catalog)
            if (info["total_jobs"] != 1800 or info["shard_sizes"] != [450]*N_SHARDS
                    or not info["zero_leakage"]):
                raise ValueError("unexpected R6 catalog")
            status = self.parallel({f"shard_{k}": k for k in range(N_SHARDS)})
            if status != "ok":
                self.publish(status)
                return 1
            self.single("merge_split", "--data-dir", str(SHARDS), "--out-dir", str(CLEAN_BO),
                        "--replay-ratio", "0.30", "--num-shards", str(N_SHARDS))
        self.data = read(CLEAN_BO / "data_summary.json")
        if (not self.data["zero_leakage"] or self.data["identity_overlap"] or
                self.data["roundtrip_rate"] != 1. or not self.data["train"]):
            raise ValueError("unsafe training data")
        self.phase = "train_eval"
        status = self.parallel({name: ARMS[name]["gpu"] for name in args.only_arms})
        self.publish(status)
        return int(status != "ok")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-data", action="store_true")
    parser.add_argument("--only-arms", nargs="+", help="space- or comma-separated arm names")
    args = parser.parse_args(argv)
    names = [s.strip() for item in (args.only_arms or DEFAULT_ARMS) for s in item.split(",")]
    names = [f"R6-{s}" if len(s) == 1 else s for s in names]
    if len(set(names)) != len(names) or not set(names) <= ARMS.keys():
        parser.error("choose distinct arms from " + ", ".join(ARMS))
    args.only_arms = names
    return args


def main():
    args = parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    with open(f"/tmp/yue2-r6-pipeline-{os.getuid()}.lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        signal.signal(signal.SIGTERM, signal.default_int_handler)
        supervisor = Supervisor()
        try:
            return supervisor.run(args)
        except BaseException as exc:
            stop_workers(supervisor.children)
            supervisor.publish("failed", error=repr(exc))
            raise


if __name__ == "__main__":
    sys.exit(main())
