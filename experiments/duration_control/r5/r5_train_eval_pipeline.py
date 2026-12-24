"""Run independent R5 training and evaluation processes with one GPU per arm.

--runs-json accepts a JSON file or an inline list of objects. Each object
specifies arm, gpu and data_dir (absolute or relative to r5/data) and may
override the training defaults and eval_base_v4.
"""
import argparse
import fcntl
import json
import os
import shlex
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

from r5_common import DATA, HERE, OUT, gpu_uuids, read, save, utc
from r5_data_pipeline import Telemetry, mem_available, stop_workers
from r5_train_lora import DEFAULT_WEIGHTS, parse_args as train_args

STAGGER = 5
INTERVAL = 10
DEFAULTS = dict(lr=2.5e-5, rank=16, alpha=32, beta=0.0, weights=DEFAULT_WEIGHTS, epochs=3)
DEFAULT_RUNS = [
    dict(arm="R5-A", gpu=0, data_dir="clean_mix", eval_base_v4=True),
    dict(arm="R5-B", gpu=1, data_dir="pool1_only"),
    dict(arm="R5-C", gpu=2, data_dir="clean_mix", lr=1.5e-5),
    dict(arm="R5-D", gpu=3, data_dir="clean_mix", beta=.05),
]
OPTIONAL = ("dropout", "target_steps_per_epoch", "pack", "chunk", "ckpt_layers", "seed")


def load_runs(source=None):
    runs = DEFAULT_RUNS
    if source:
        source = str(source).strip()
        runs = json.loads(source) if source.startswith(("[", "{")) else read(Path(source))
        if isinstance(runs, dict):
            runs = runs["runs"]
    if not isinstance(runs, list) or not runs:
        raise ValueError("expected a nonempty list of runs")
    result = []
    for item in runs:
        run = {**DEFAULTS, "eval_base_v4": False, **item}
        extra = set(run) - set(DEFAULTS) - set(OPTIONAL) - {"arm", "gpu", "data_dir", "eval_base_v4"}
        if extra or not {"gpu", "arm", "data_dir"} <= run.keys():
            raise ValueError(f"expected arm, gpu, data_dir and known options, unexpected keys {extra}")
        if type(run["gpu"]) is not int or run["gpu"] < 0 or type(run["eval_base_v4"]) is not bool:
            raise ValueError("expected a nonnegative GPU index and boolean eval_base_v4")
        run["data_dir"] = str(DATA / run["data_dir"])
        if isinstance(run["weights"], list):
            run["weights"] = ",".join(map(str, run["weights"]))
        train, _ = commands(run)
        config = train_args(train[2:])
        if config.epochs < 3:
            raise ValueError("evaluation requires checkpoints for epochs 1, 2 and 3")
        result.append(run)
    for key in ("arm", "gpu"):
        if len({r[key] for r in result}) != len(result):
            raise ValueError(f"duplicate {key} in grid")
    return result


def commands(run):
    arm, data = run["arm"], run["data_dir"]
    folder = str(OUT / "runs" / arm)
    train = [sys.executable, str(HERE / "r5_train_lora.py"), "--run-name", arm,
             "--out-dir", folder, "--data-dir", data]
    for option in (*DEFAULTS, *OPTIONAL):
        if option in run:
            train += ["--" + option.replace("_", "-"), str(run[option])]
    evaluate = [sys.executable, str(HERE / "r5_eval_run.py"), "--run-dir", folder,
                "--arm-name", arm, "--data-dir", data]
    if run["eval_base_v4"]:
        evaluate.append("--eval-base-v4")
    return train, evaluate


def worker_env(gpu):
    cache = OUT / "cache" / f"gpu{gpu}"
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), CUDA_DEVICE_ORDER="PCI_BUS_ID",
               PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1", R5_CACHE_ROOT=str(cache))
    for name, sub in (("TORCHINDUCTOR_CACHE_DIR", "inductor"), ("TRITON_CACHE_DIR", "triton"),
                      ("XDG_CACHE_HOME", "cache"), ("VLLM_CACHE_ROOT", "vllm")):
        path = cache / sub
        path.mkdir(parents=True, exist_ok=True)
        env[name] = str(path)
    env.setdefault("HF_HOME", "/workspace/hf_cache")
    env.setdefault("OMP_NUM_THREADS", "2")
    env.setdefault("MKL_NUM_THREADS", "2")
    return env


def launch(run):
    folder = OUT / "runs" / run["arm"]
    folder.mkdir(parents=True, exist_ok=True)
    for name in ("train_trace.jsonl", "checkpoints", "progress.json", "eval_summary.json"):
        if (folder / name).exists():
            raise FileExistsError(f"refusing to reuse {folder / name}")
    train, evaluate = commands(run)
    command = shlex.join(train) + " && exec " + shlex.join(evaluate)
    with (folder / "pipeline.log").open("x") as log:
        print(utc(), command, file=log, flush=True)
        return subprocess.Popen(["bash", "-c", command], env=worker_env(run["gpu"]),
                                stdout=log, stderr=subprocess.STDOUT, start_new_session=True)


def final_status(states):
    count = sum(s["status"] == "ok" for s in states.values())
    return "ok" if count == len(states) else "partial" if count else "failed"


class Supervisor:
    def __init__(self, runs):
        self.runs = runs
        self.workers = {}
        self.states = {r["arm"]: dict(gpu=r["gpu"], status="pending", progress={},
                                      log=str(OUT / "runs" / r["arm"] / "pipeline.log")) for r in runs}
        self.telemetry = None
        self.started = time.monotonic()

    def fail(self, arm, reason):
        state = self.states[arm]
        state.update(status="failed", error=str(reason)[:1000])
        print(utc(), arm, "failed", state["error"], file=sys.stderr, flush=True)
        if arm in self.workers:
            try:
                with Path(state["log"]).open("a") as log:
                    print(utc(), state["error"], file=log)
            except OSError as exc:
                state["log_error"] = str(exc)

    def start(self, run):
        arm = run["arm"]
        try:
            worker = launch(run)
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            self.fail(arm, exc)
            return
        self.workers[arm] = worker
        self.states[arm].update(status="running", pid=worker.pid, started=time.time())

    def collect(self):
        for arm, proc in self.workers.items():
            state = self.states[arm]
            if state["status"] != "running":
                continue
            folder = OUT / "runs" / arm
            code = proc.poll()
            try:
                state["progress"] = read(folder / "progress.json")
                state.pop("progress_error", None)
            except (OSError, ValueError) as exc:
                if code is not None or not isinstance(exc, FileNotFoundError):
                    state["progress_error"] = str(exc)
            if code is None:
                continue
            state.update(exit_code=code, finished=time.time())
            if code:
                self.fail(arm, f"train/eval process exited with code {code}")
                continue
            try:
                result = read(folder / "eval_summary.json")
                if result["status"] != "ok" or result["arm_name"] != arm:
                    raise ValueError("evaluation did not complete for this arm")
                state.update(status="ok", best_epoch=result["best_epoch"])
            except (OSError, ValueError, KeyError, TypeError) as exc:
                self.fail(arm, f"invalid evaluation result: {exc}")

    def publish(self, status):
        warnings, gpus = [], []
        try:
            if self.telemetry is None:
                self.telemetry = Telemetry(gpu_uuids())
            gpus = self.telemetry.sample()
        except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
            self.telemetry = None
            warnings.append(f"GPU telemetry unavailable: {exc}")
        for arm, state in self.states.items():
            if state["status"] != "running":
                continue
            gpu = state["gpu"]
            progress = state["progress"]
            if gpu >= len(gpus):
                warnings.append(f"{arm} GPU {gpu} missing")
            elif gpus[gpu]["low_s"] >= 60:
                warnings.append(f"{arm} GPU {gpu} rolling utilization below 40%")
            now = time.time()
            if now - state["started"] >= 300 and (
                    not progress.get("step") or now - progress.get("t", 0) >= 300):
                warnings.append(f"{arm} check useful progress")
        save(OUT / "train_status.json", dict(status=status, utc=utc(), runs=self.states, gpus=gpus,
             wall_s=round(time.monotonic() - self.started, 2), mem_available_mib=mem_available(),
             disk_free_gb=round(shutil.disk_usage(OUT).free / 1e9, 3), warnings=warnings))

    def run(self):
        next_sample = next_launch = time.monotonic()
        pending = iter(self.runs)
        run = next(pending)
        while True:
            now = time.monotonic()
            if run is not None and now >= next_launch:
                self.start(run)
                run = next(pending, None)
                next_launch = time.monotonic() + STAGGER
            if now >= next_sample:
                self.collect()
                if all(s["status"] in ("failed", "ok") for s in self.states.values()):
                    status = final_status(self.states)
                    self.publish(status)
                    return 0 if status == "ok" else 1
                self.publish("running")
                next_sample = now + INTERVAL
            due = min(next_sample, next_launch) if run is not None else next_sample
            time.sleep(max(0, due - time.monotonic()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-json", help="grid JSON path or inline JSON list")
    runs = load_runs(parser.parse_args().runs_json)
    OUT.mkdir(parents=True, exist_ok=True)
    with open(f"/tmp/yue2-r5-train-eval-{os.getuid()}.lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        supervisor = Supervisor(runs)
        signal.signal(signal.SIGTERM, signal.default_int_handler)
        try:
            return supervisor.run()
        except KeyboardInterrupt:
            stop_workers(supervisor.workers)
            supervisor.collect()
            supervisor.publish("cancelled")
            return 130


if __name__ == "__main__":
    sys.exit(main())
