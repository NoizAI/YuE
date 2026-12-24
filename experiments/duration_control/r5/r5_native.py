"""One visible GPU per process, including vLLM child processes."""
import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

from r5_common import utc


def configure_shard_env(shard):
    if shard < 0:
        raise ValueError("negative shard index")
    visible = os.environ.setdefault("CUDA_VISIBLE_DEVICES", str(shard))
    if visible != str(shard) and not (visible.startswith("GPU-") and "," not in visible):
        raise ValueError(f"expected one GPU for shard {shard}, got {visible!r}")
    base = Path(os.environ.get("R5_CACHE_ROOT", "/workspace/yue2-exp/r5/cache")) / f"gpu{shard}"
    for env, name in (("VLLM_CACHE_ROOT", "vllm"), ("TORCHINDUCTOR_CACHE_DIR", "inductor"),
                      ("TRITON_CACHE_DIR", "triton"), ("XDG_CACHE_HOME", "cache")):
        path = base / name
        path.mkdir(exist_ok=True, parents=True)
        os.environ[env] = str(path)
    os.environ.setdefault("HF_HOME", "/workspace/hf_cache")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")


@contextmanager
def engine(max_num_seqs=20, gpu_mem_util=0.78):
    from yue2 import YuE2Pipeline
    from yue2.fast import preload_vllm
    import duration_planner as dp

    pipe = YuE2Pipeline(dp.MODEL, dp.VAE, backend="vllm", device="cuda", progress=False,
                        verify_hashes=False, vllm_max_num_seqs=max_num_seqs,
                        vllm_gpu_memory_utilization=gpu_mem_util)
    try:
        preload_vllm(pipe)
        print("vLLM ready", utc(), flush=True)
        with ThreadPoolExecutor(max_num_seqs) as workers:
            yield pipe, workers
    finally:
        pipe.close()


def native(p, pipe):
    from r2_protocol import describe

    plan = pipe.plan(style=p["style"], lyrics=p["lyrics"], seed=p["seed"], id=p["id"])
    if plan.timing["backend_actual"] != "vllm":
        raise RuntimeError("unexpected non-vLLM plan")
    row = describe(plan.abc, plan.truncated, end_reason="token_limit" if plan.truncated
                   else "sampled_abc_end")
    return dict(**p, **row, pool=1, tokens=plan.timing["output_tokens"],
                wall_s=plan.timing["seconds"])
