"""Whole-song varlen FlashAttention and one weighted FP32 CE denominator per update."""
import json
import math
import random
import time
from dataclasses import dataclass

import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from r4_common import (CHECKS, DATA, OUT, SEED, EPOCHS, STEPS_PER_EPOCH, TARGET_STEPS,
                       Progress, append, read, rows, save, utc)
from r4_protocol import annotate_r4_for_training, prompt_ids, tokenizer
import duration_planner as dp
import plan_model as pm
from plan_batches import Batch
from types import MethodType
import re
from plan_model import TARGET, YuE2ForCausalLM, LoraConfig, TaskType, get_peft_model

LR, BETA, PACK, CHUNK, CKPT_LAYERS = 5e-5, .05, 8192, 256, 12
pm.PACK = PACK


def setup_r4(model_dir):
    model = YuE2ForCausalLM.from_pretrained(
        str(model_dir), dtype=torch.bfloat16, local_files_only=True
    )
    model.config.use_cache = False
    cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=TARGET,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )
    matched = {n for n, _ in model.named_modules() if re.fullmatch(TARGET, n)}
    assert len(matched) == 196
    # Keep unused NAR and audio modules frozen on host. No active CPU operations.
    net = get_peft_model(model, cfg, autocast_adapter_dtype=False)
    assert net.get_base_model() is model and not model.is_gradient_checkpointing
    for part in (model.model.embed_tokens, model.model.norm, model.lm_head):
        part.cuda()
    for layer in model.model.layers:
        for name, part in layer.named_children():
            if not name.startswith("nar_"):
                part.cuda()
        layer.self_attn.forward = MethodType(pm.attention, layer.self_attn)
    injected = {n for n, m in model.named_modules() if hasattr(m, "lora_A")}
    assert matched == injected
    expected = {f"{n}.lora_{ab}.default.weight" for n in matched for ab in "AB"}
    params = {n: p for n, p in model.named_parameters() if p.requires_grad}
    assert set(params) == expected
    assert all(p.is_cuda and p.dtype == torch.bfloat16 for p in params.values())
    assert all(
        not p.requires_grad
        for n, p in model.named_parameters()
        if any(k in n for k in ("nar_", "norm", "embed_tokens", "lm_head"))
    )
    total = sum(p.numel() for p in model.parameters() if p.is_cuda)
    blocks = sum(p.numel() for p in model.model.layers.parameters() if p.is_cuda)
    trainable = sum(p.numel() for p in params.values())
    audit = {
        "target_modules": TARGET,
        "matched_ar": len(injected),
        "matched_nar": sum("nar_" in k for k in injected),
        "r": cfg.r,
        "lora_alpha": cfg.lora_alpha,
        "lora_dropout": cfg.lora_dropout,
        "bias": cfg.bias,
        "task_type": cfg.task_type.value,
        "trainable_params": trainable,
        "ar_path_base_params": total - trainable,
        "ar_blocks_base_params": blocks - trainable,
        "trainable_pct_ar_path": 100 * trainable / total,
        "trainable_pct_ar_blocks": 100 * trainable / blocks,
        "frozen_non_lora": True,
        "adapters": {},
    }
    return net, model, list(params.values()), audit





def encode(row, replay=False):
    ids, first, w, types, kl = annotate_r4_for_training(
        prompt_ids(row, tokenizer(), not replay), row["stripped_abc"], row["target_s"],
        vanilla=replay, verify=False)
    assert ids[first-1] == dp.ABC_START and first > 1 and ids[-1] == dp.ABC_END
    return (np.asarray(ids, dtype=np.int64), np.asarray(w, dtype=np.float32),
            np.asarray(types, dtype=np.uint8), np.asarray(kl, dtype=np.uint8))


@dataclass
class Weighted(Batch):
    weights: torch.Tensor
    types: torch.Tensor
    denominator: float
    kl_mask: torch.Tensor
    counts: tuple
    ref_h: torch.Tensor | None = None

    def cuda(self):
        b = super().cuda()
        return Weighted(**vars(b), weights=self.weights.cuda(non_blocking=True),
                        types=self.types.cuda(non_blocking=True), denominator=self.denominator,
                        kl_mask=self.kl_mask.cuda(non_blocking=True), counts=self.counts,
                        ref_h=self.ref_h.cuda(non_blocking=True) if self.ref_h is not None else None)


def pack(songs):
    ids, weights, types, kl = map(np.concatenate, zip(*(s[:4] for s in songs)))
    ref_parts = [s[4] if len(s) > 4 else None for s in songs]
    ref_h = torch.cat(ref_parts, dim=0) if all(r is not None for r in ref_parts) else None
    lengths = [len(x[0]) for x in songs]
    cu = np.cumsum([0, *lengths], dtype=np.int32)
    positions = np.concatenate([np.arange(n) for n in lengths])
    labels = np.where(weights > 0, ids, -100)
    idx = np.flatnonzero(labels[1:] != -100)
    active = weights[idx+1]
    assert np.all(labels[cu[:-1]] == -100) and len(ids) <= pm.PACK
    if ref_h is not None:
        assert ref_h.shape[0] == len(idx), (ref_h.shape, len(idx))
    return Weighted(torch.from_numpy(ids[None]), torch.from_numpy(positions[None]),
                    torch.from_numpy(cu), torch.from_numpy(idx), torch.from_numpy(labels[1:][idx]),
                    max(lengths), torch.from_numpy(active), torch.from_numpy(types[idx+1]),
                    float(active.sum()), torch.from_numpy(kl[idx+1]),
                    tuple(np.bincount(types[idx+1], minlength=4).tolist()), ref_h)


def batches(items, epoch):
    rng = random.Random(SEED + epoch)
    order = list(items)
    rng.shuffle(order)
    order.sort(key=lambda s: -len(s[0]))
    bins, free = [], []
    for song in order:
        n = len(song[0])
        k = next((i for i, size in enumerate(free) if n <= size), len(bins))
        if k == len(bins):
            bins.append([])
            free.append(PACK)
        bins[k].append(song)
        free[k] -= n
    rng.shuffle(bins)
    for group in bins:
        rng.shuffle(group)
    return [pack(group) for group in bins]


def windows(packs):
    # Partition the shuffled packs into exactly 140 nonempty windows. Pick
    # boundaries close to equal cumulative token counts, without splitting songs.
    assert len(packs) >= STEPS_PER_EPOCH
    cumulative = np.cumsum([0] + [p.n for p in packs])
    boundaries = [0]
    for i in range(1, STEPS_PER_EPOCH):
        target = cumulative[-1] * i / STEPS_PER_EPOCH
        j = int(np.searchsorted(cumulative, target))
        j -= int(cumulative[j]-target > target-cumulative[j-1])
        boundaries.append(max(boundaries[-1]+1, min(j, len(packs)-STEPS_PER_EPOCH+i)))
    boundaries.append(len(packs))
    return [packs[a:b] for a, b in zip(boundaries, boundaries[1:])]


def train_forward(model, compiled, ckpt_layers=CKPT_LAYERS):
    """Optionally recompute the first ``ckpt_layers`` blocks; preserve dropout RNG."""
    from torch.utils.checkpoint import checkpoint
    forward = compiled or pm.DecoderLayer.forward

    def checkpointed(layer, *args, **kwargs):
        return checkpoint(forward, layer, *args, use_reentrant=False, preserve_rng_state=True, **kwargs)

    pm.set_compiled(model, forward)
    for layer in model.model.layers[:ckpt_layers]:
        layer.forward = MethodType(checkpointed, layer)


def precompute_refs(net, model, songs, progress=None, label="precompute_refs"):
    """Run frozen base model ONCE over packed batches and store active hidden states on CPU."""
    pm.set_compiled(model, None)
    was_training = model.training
    model.eval()
    # Pack indices in length-descending bins so varlen_attn runs near peak saturation
    indexed = sorted(enumerate(songs), key=lambda x: -len(x[1][0]))
    bins, free = [], []
    for pos, song in indexed:
        n = len(song[0])
        k = next((i for i, size in enumerate(free) if n <= size), len(bins))
        if k == len(bins):
            bins.append([])
            free.append(PACK)
        bins[k].append((pos, song))
        free[k] -= n
    refs = [None] * len(songs)
    done = 0
    with net.disable_adapter(), torch.no_grad():
        for group in bins:
            b = pack([s for _, s in group]).cuda()
            states = pm.hidden(model, b)[0, :-1].index_select(0, b.idx).cpu()
            offset = 0
            for pos, song in group:
                n_act = int(np.count_nonzero(song[1][1:] > 0))
                refs[pos] = states[offset:offset+n_act].contiguous()
                offset += n_act
            assert offset == states.shape[0]
            done += len(group)
            if progress is not None:
                progress.update(operation=label, precomputed=done, precompute_total=len(songs))
    if was_training:
        model.train()
    return [(*song[:4], ref) for song, ref in zip(songs, refs, strict=True)]


def reference(net, model, batch, compiled=None):
    # Keep disable_adapter and its submodules out of Dynamo's training graph.
    if model.training:
        pm.set_compiled(model, None)
    try:
        with net.disable_adapter(), torch.no_grad():
            return pm.hidden(model, batch)
    finally:
        if model.training:
            train_forward(model, compiled)


def objective(model, states, ref_states, batch, window_weight=None):
    assert not model.lm_head.weight.requires_grad
    active = states[0, :-1].index_select(0, batch.idx)
    if ref_states.ndim == 3:
        assert not ref_states.requires_grad
        ref = ref_states[0, :-1].index_select(0, batch.idx)
    else:
        assert not ref_states.requires_grad and ref_states.shape == active.shape
        ref = ref_states
    stats = active.new_zeros(6, dtype=torch.float32)
    grads = []
    inputs = (active, ref, batch.y, batch.weights, batch.types, batch.kl_mask)
    for x, rx, y, w, kind, mask in zip(*(v.split(CHUNK) for v in inputs), strict=True):
        if window_weight is not None:
            x = x.detach().requires_grad_()
        logits = model.lm_head(x).float()
        log_p = F.log_softmax(logits, -1)
        ce = -log_p.gather(-1, y.unsqueeze(-1)).squeeze(-1)
        idx_kl = mask.nonzero(as_tuple=True)[0]
        if idx_kl.numel() > 0:
            with torch.no_grad():
                log_ref = F.log_softmax(model.lm_head(rx.index_select(0, idx_kl)).float(), -1)
            kl_vals = (log_ref.exp() * (log_ref - log_p.index_select(0, idx_kl))).sum(-1)
            kl_sum = kl_vals.sum()
            del log_ref, kl_vals
        else:
            kl_sum = log_p.new_zeros(())
        loss = (ce * w).sum() + BETA * kl_sum
        stats[0] += loss.detach()
        stats[1] += (ce.detach() * w).sum()
        stats[5] += kl_sum.detach()
        if window_weight is not None:
            grads.append(torch.autograd.grad(loss / window_weight, x)[0])
        else:
            for i in (1, 2, 3):
                stats[1+i] += (ce * (kind == i)).sum()
        del log_p, logits, loss, ce
    if window_weight is not None:
        active.backward(torch.cat(grads))
    return stats


def init():
    assert torch.cuda.device_count() == 1 and torch.cuda.is_bf16_supported()
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    # cuBLAS chose different K/V projection reductions at 936 and 8192
    # tokens on this 5090. cuBLASLt keeps the BF16 path invariant to packing.
    torch.backends.cuda.preferred_blas_library("cublaslt")
    torch.manual_seed(SEED)
    random.seed(SEED)
    np.random.seed(SEED)
    net, model, params, audit = setup_r4(dp.MODEL)
    assert audit["matched_ar"] == 196 and audit["matched_nar"] == 0
    assert (audit["r"], audit["lora_alpha"], audit["lora_dropout"]) == (16, 32, .05)
    return net, model, params, audit


def parity_songs():
    from align_lrc_abc import strip_labels
    from r2_prompts import QQ
    choices = {0: []}
    for r in rows(QQ/"train_unique.jsonl"):
        prompt, raw = strip_labels(r["prompt"], r["abc"])
        song = dict(id=r["id"], stripped_abc=raw, lyrics=prompt.split("[Lyrics]\n")[1].strip(),
                    style=r["tags"], target_s=r["target_s"], seed=SEED)
        try:
            encoded = encode(song)
        except ValueError:
            continue  # legacy annotations need not be native BPE boundaries
        size = len(encoded[0])
        for n in sorted(choices, reverse=True):
            if n+size <= PACK and n+size not in choices:
                choices[n+size] = choices[n] + [(r["id"], encoded)]
        if PACK in choices:
            return choices[PACK]
    raise ValueError("no whole-song 8192 fixture")


def parity():
    from torch._dynamo.utils import counters
    samples = parity_songs()
    pair = [x for _, x in samples]
    net, model, params, audit = init()
    model.eval()
    pair_ref = precompute_refs(net, model, pair)
    b = pack(pair_ref).cuda()
    with torch.no_grad():
        states = pm.hidden(model, b)
        ref_states = reference(net, model, b)
        init_diff = (states-ref_states).abs().max().item()
        pre_ref_diff = (b.ref_h - ref_states[0, :-1].index_select(0, b.idx)).abs().max().item()
        stats = objective(model, states, b.ref_h, b)
        packed = stats[0].item()/b.denominator
        kl = stats[5].item()/b.counts[0]
        ref = 0.
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            for x, w, _, kl_mask in pair:
                ids, weights = torch.from_numpy(x).cuda(), torch.from_numpy(w).cuda()
                logits = model(input_ids=ids[None], use_cache=False).logits[0, :-1].float()
                with net.disable_adapter():
                    base = model(input_ids=ids[None], use_cache=False).logits[0, :-1].float()
                ce = F.cross_entropy(logits, ids[1:], reduction="none")
                q = base.log_softmax(-1)
                k = (q.exp()*(q-logits.log_softmax(-1))).sum(-1)
                expected = (ce*weights[1:] + BETA*k*torch.from_numpy(kl_mask[1:]).cuda()).sum().item()
                ref += expected
                del logits, base, q
        ref /= b.denominator
        n = len(pair[0][0])
        halves = [slice(None, n), slice(n, None)]
        diffs = []
        original = b.ids
        for src, dst in (halves, halves[::-1]):
            b.ids = original.clone()
            b.ids[:, src] = 17
            diffs.append((states[:, dst] - pm.hidden(model, b)[:, dst]).abs().max().item())
        b.ids = original
        assert max(diffs) == 0 and init_diff < 1e-3 and pre_ref_diff == 0.0 and abs(kl) < 1e-6 and abs(ref-packed) < 1e-3, (
            diffs, init_diff, pre_ref_diff, kl, ref, packed)
    full = b
    assert full.n == PACK
    model.train()
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=.01, fused=True)
    compiled = torch.compile(pm.DecoderLayer.forward, dynamic=True, fullgraph=True)

    def step(forward):
        train_forward(model, forward, CKPT_LAYERS)
        torch.cuda.synchronize()
        start = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        loss = objective(model, pm.hidden(model, full), full.ref_h, full, full.denominator)
        torch.nn.utils.clip_grad_norm_(params, 1., foreach=True, error_if_nonfinite=True)
        opt.step()
        torch.cuda.synchronize()
        assert torch.isfinite(loss).all()
        return time.perf_counter()-start

    torch.cuda.reset_peak_memory_stats()
    step(None)
    eager = step(None)
    print("8192 eager (precomputed ref)", eager, "peak GiB", torch.cuda.max_memory_allocated()/2**30, flush=True)
    warmup = step(compiled)
    graphs = counters["stats"]["unique_graphs"]
    latency = step(compiled)
    delta = counters["stats"]["unique_graphs"] - graphs
    peak = torch.cuda.max_memory_allocated()/2**30
    pm.set_compiled(model, None)
    model.eval()
    drift = (reference(net, model, b)-ref_states).abs().max().item()
    result = dict(blas="cublaslt", packed=packed, unpacked=ref, loss_diff=abs(ref-packed), kl_at_init=kl,
                  ids=[sid for sid, _ in samples], ref_max_abs_diff=max(init_diff, drift),
                  precomputed_ref_max_diff=pre_ref_diff,
                  cross_song_isolation=max(diffs), bidirectional=diffs, n_tokens=full.n,
                  type_counts=full.counts, weight_sum=full.denominator, chunk=CHUNK,
                  peak_vram_gib=peak, checkpointed_layers=CKPT_LAYERS, eager_step_s=eager, compiled_step_s=latency,
                  compile_warmup_s=warmup, extra_graphs=delta, reference="precomputed disable_adapter",
                  lora=audit, target_steps=TARGET_STEPS, utc=utc())
    assert peak < 28.0 and delta == 0 and graphs > 0 and drift < 1e-3, result
    return result


@torch.no_grad()
def validate(net, model, held, progress):
    pm.set_compiled(model, None)
    model.eval()
    metrics = {}
    for kind, packs in held.items():
        progress.update(operation="validation_" + kind)
        total = torch.zeros(6, device="cuda")
        for batch in packs:
            b = batch.cuda()
            ref = b.ref_h if b.ref_h is not None else reference(net, model, b)
            total += objective(model, pm.hidden(model, b), ref, b)
        loss, ce, mid, close, end, kl = total.tolist()
        metrics["val_loss_"+kind] = ce / sum(x.denominator for x in packs)
        if kind == "duration_weighted":
            counts = np.sum([x.counts for x in packs], axis=0)
            assert min(counts) > 0
            metrics.update(val_loss_mid_section=mid/counts[1], val_loss_close_section=close/counts[2],
                           val_loss_closing_decision=end/counts[3], val_kl_music=kl/counts[0],
                           val_objective=loss/sum(x.denominator for x in packs))
    assert all(math.isfinite(v) for v in metrics.values())
    return metrics


def checkpoint(net, epoch):
    from safetensors import safe_open
    parent = OUT / "checkpoints"
    folder = parent / f".epoch{epoch}.tmp"
    folder.mkdir(parents=True)
    net.save_pretrained(folder, safe_serialization=True, save_embedding_layers=False)
    with safe_open(folder / "adapter_model.safetensors", framework="pt", device="cpu") as f:
        assert len(f.keys()) == 392 and all(".lora_" in k and "nar_" not in k for k in f.keys())
    assert read(folder / "adapter_config.json")["r"] == 16
    folder.rename(parent / f"epoch{epoch}")


def train():
    from torch.utils.tensorboard import SummaryWriter
    progress = Progress("train", TARGET_STEPS, "optimizer_steps")
    evidence = read(CHECKS / "parity.json")
    assert evidence["loss_diff"] < 1e-3 and evidence["cross_song_isolation"] == 0.
    assert read(OUT/"data_summary.json")["zero_leakage"]
    with (DATA / "train.jsonl").open() as f:
        songs = [encode(r, r["replay"]) for r in map(json.loads, f)]
    with (DATA / "val.jsonl").open() as f:
        val = list(map(json.loads, f))
    held = {name: [encode(r, vanilla) for r in val]
            for name, vanilla in [("duration_weighted", False), ("vanilla", True)]}
    assert max(len(x[0]) for seq in [songs, *held.values()] for x in seq) <= PACK
    net, model, params, audit = init()
    assert audit == evidence["lora"]
    t_ref0 = time.perf_counter()
    progress.update(operation="precompute_refs_train")
    songs = precompute_refs(net, model, songs, progress, "precompute_refs_train")
    held = {k: batches(precompute_refs(net, model, v, progress, "precompute_refs_" + k), 0)
            for k, v in held.items()}
    ref_precompute_s = time.perf_counter() - t_ref0
    print(f"Precomputed frozen base refs in {ref_precompute_s:.1f}s", flush=True)
    groups = [windows(batches(songs, epoch)) for epoch in range(1, EPOCHS+1)]
    progress.total = steps = sum(map(len, groups))
    assert steps == TARGET_STEPS
    warmup = max(1, round(.05*steps))
    optimizer = torch.optim.AdamW(params, lr=LR, weight_decay=.01, fused=True)
    summary = dict(started=utc(), audit=audit, validation=[], epochs=EPOCHS, steps=steps,
                   warmup=warmup, learning_rate=LR, weight_decay=.01, max_grad_norm=1.,
                   steps_per_epoch=STEPS_PER_EPOCH, pack=pm.PACK, precision="bf16", ce="fp32", beta=BETA, chunk=CHUNK,
                   ckpt_layers=CKPT_LAYERS, ref_precompute_s=ref_precompute_s,
                   total_vram_gib=torch.cuda.get_device_properties(0).total_memory / 2**30)
    step = 0
    with SummaryWriter(str(OUT / "tensorboard" / "r4_native_r16")) as writer, \
            (OUT / "train_trace.jsonl").open("x") as log:
        def evaluate(epoch):
            metrics = validate(net, model, held, progress)
            append(log, {**metrics, "epoch": epoch, "step": step, "utc": utc(), "operation": "validation"})
            for k, v in metrics.items():
                writer.add_scalar(k, v, step)
            writer.flush()
            summary["validation"].append(dict(epoch=epoch, step=step, **metrics))
            save(OUT / "training.json", summary)
            progress.update(step, validation=metrics)

        compiled = torch.compile(pm.DecoderLayer.forward, dynamic=True, fullgraph=True)
        for epoch, epoch_groups in enumerate(groups, 1):
            model.train()
            train_forward(model, compiled, CKPT_LAYERS)
            progress.update(operation="compile" if epoch == 1 else "train", epoch=epoch)
            for group in epoch_groups:
                started = time.perf_counter()
                step += 1
                lr = (LR*step/warmup if step <= warmup else LR*.5*(
                    1 + math.cos(math.pi*(step-warmup)/(steps-warmup))))
                optimizer.param_groups[0]["lr"] = lr
                optimizer.zero_grad(set_to_none=True)
                denominator = sum(b.denominator for b in group)
                loss = torch.zeros((), device="cuda")
                tokens = sum(b.n for b in group)
                for cpu in group:
                    b = cpu.cuda()
                    loss += objective(model, pm.hidden(model, b), b.ref_h, b, denominator)[0]
                norm = torch.nn.utils.clip_grad_norm_(params, 1., foreach=True, error_if_nonfinite=True)
                ce, norm = torch.stack([loss/denominator, norm.float()]).tolist()
                if not math.isfinite(ce):
                    raise FloatingPointError("non-finite train loss")
                optimizer.step()
                torch.cuda.synchronize()
                wall = time.perf_counter() - started
                metrics = dict(train_loss=ce, grad_norm=norm, lr=lr, tok_s=tokens/wall,
                               peak_vram_gib=torch.cuda.max_memory_allocated()/2**30)
                for k, v in metrics.items():
                    writer.add_scalar(k, v, step)
                detail = dict(operation="train", epoch=epoch, step_s=wall, weight_sum=denominator,
                              tokens=tokens, warmup=step <= warmup, **metrics)
                append(log, dict(utc=utc(), step=step, rank=0, active_gpus=1, assigned_gpus=1,
                                 eager_fallback_count=0, eager_fallback_reasons={},
                                 ungraphed_batches=len(group), capture_skipped={"torch_compile_varlen": len(group)},
                                 total_vram_gib=summary["total_vram_gib"], **detail))
                progress.update(step, **detail, rank=0, active_gpus=1, assigned_gpus=1,
                                eager_fallback_count=0, eager_fallback_reasons={},
                                ungraphed_batches=len(group), capture_skipped={"torch_compile_varlen": len(group)},
                                 total_vram_gib=summary["total_vram_gib"])
            evaluate(epoch)
            checkpoint(net, epoch)
        assert step == steps
        summary["finished"] = utc()
        save(OUT / "training.json", summary)


if __name__ == "__main__":
    train()
