"""vLLM entry points run in isolated worker processes."""
import os
import time
from r4_common import CHECKS, SEED, exclusions, leaked, save, utc
from r2_native import barrier as native_barrier, engine, native
from r2_prompts import qq


def barrier():
    released = native_barrier()
    if released["used_mib"] >= 50:
        raise RuntimeError(f"VRAM still in use: {released}")
    return released


def smoke():
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "0"
    blocked = exclusions()
    inputs = []
    for p in qq("train_unique"):
        if 6 <= p["n_lines"] <= 18 and not leaked(p, blocked):
            inputs.append(dict(p, id="smoke-"+p["source_id"], seed=SEED+len(inputs)))
        if len(inputs) == 3:
            break
    start = time.time()
    with engine() as (pipe, workers):
        results = list(workers.map(lambda p: native(p, pipe), inputs))
    save(CHECKS/"smoke_songs.json", results)
    assert len(results) == 3 and all(r["abc_valid"] and r["tokens"] > 0 for r in results)
    return dict(valid=3, backend="vllm", cuda_visible_devices="0", ids=[x["id"] for x in inputs],
                seconds=time.time()-start, closed=True, utc=utc())
