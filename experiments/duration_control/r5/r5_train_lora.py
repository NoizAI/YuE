"""Single-GPU AR LoRA for R5. Run independent experiments in separate processes."""
import argparse
import math
import os
import random
import re
import time
from pathlib import Path
from types import MethodType, SimpleNamespace

from r5_common import DATA, OUT, SEED, Progress, append, read, rows, save, utc
from r4_protocol import annotate_r4_for_training, prompt_ids, tokenizer

DEFAULT_WEIGHTS = "1.0,1.2,2.5,4.0"


def parse_weights(text):
    weights = tuple(map(float, text.split(",")))
    if len(weights) != 4 or not all(math.isfinite(w) and w > 0 for w in weights):
        raise ValueError("expected four positive finite weights")
    return weights


def weight_map(original, types, weights, replay=False):
    # Keep both prompt and forced clock positions masked, including masked type 0.
    return [0. if not w else 1. if replay else weights[k] for w, k in zip(original, types)]


def annotate_r5(row, weights, replay=None):
    import numpy as np
    import duration_planner as dp

    if replay is None:
        replay = row["replay"]
    tok = tokenizer()
    ids, first, original, types, kl = annotate_r4_for_training(
        prompt_ids(row, tok, not replay), row["stripped_abc"], row["target_s"],
        tok=tok, vanilla=replay, verify=False)
    assert first > 1 and ids[first-1] == dp.ABC_START and ids[-1] == dp.ABC_END
    w = weight_map(original, types, weights, replay)
    return (np.asarray(ids, dtype=np.int64), np.asarray(w, dtype=np.float32),
            np.asarray(types, dtype=np.uint8), np.asarray(kl, dtype=np.uint8))


def lora_config(rank, alpha, dropout):
    from plan_model import LoraConfig, TARGET, TaskType

    return LoraConfig(r=rank, lora_alpha=alpha, lora_dropout=dropout,
                      target_modules=TARGET, bias="none", task_type=TaskType.CAUSAL_LM)


def setup(args):
    import torch
    import duration_planner as dp
    import plan_model as pm

    model = pm.YuE2ForCausalLM.from_pretrained(str(dp.MODEL), dtype=torch.bfloat16,
                                                local_files_only=True)
    model.config.use_cache = False
    cfg = lora_config(args.rank, args.alpha, args.dropout)
    matched = {n for n, _ in model.named_modules() if re.fullmatch(pm.TARGET, n)}
    assert len(matched) == 196
    net = pm.get_peft_model(model, cfg, autocast_adapter_dtype=False)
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
    audit = dict(target_modules=pm.TARGET, matched_ar=len(matched), matched_nar=0,
                 r=cfg.r, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout,
                 trainable_params=sum(p.numel() for p in params.values()))
    return net, model, list(params.values()), audit


def batches(items, epoch, args):
    from r4_train_lora import pack

    rng = random.Random(args.seed + epoch)
    order = list(items)
    rng.shuffle(order)
    order.sort(key=lambda s: -len(s[0]))
    bins, free = [], []
    for song in order:
        n = len(song[0])
        if n > args.pack:
            raise ValueError(f"whole song requires {n} tokens, pack is {args.pack}")
        k = next((i for i, size in enumerate(free) if n <= size), len(bins))
        if k == len(bins):
            bins.append([])
            free.append(args.pack)
        bins[k].append(song)
        free[k] -= n
    rng.shuffle(bins)
    for group in bins:
        rng.shuffle(group)
    return [pack(group) for group in bins]


def windows(packs, target):
    import numpy as np

    steps = target or max(1, round(len(packs) / 4))
    if not 1 <= steps <= len(packs):
        raise ValueError(f"cannot form {steps} nonempty steps from {len(packs)} packs")
    cumulative = np.cumsum([0] + [p.n for p in packs])
    bounds = [0]
    for i in range(1, steps):
        wanted = cumulative[-1] * i / steps
        j = int(np.searchsorted(cumulative, wanted))
        j -= int(cumulative[j] - wanted > wanted - cumulative[j-1])
        bounds.append(max(bounds[-1]+1, min(j, len(packs)-steps+i)))
    bounds.append(len(packs))
    return [packs[a:b] for a, b in zip(bounds, bounds[1:])]


def reference(net, model, batch, beta, compiled=None, ckpt_layers=12):
    if beta == 0:
        return None
    import torch
    import plan_model as pm

    training = model.training
    if training:
        from r4_train_lora import train_forward
        pm.set_compiled(model, None)
    try:
        with torch.no_grad(), net.disable_adapter():
            return pm.hidden(model, batch)[0, :-1].index_select(0, batch.idx)
    finally:
        if training:
            train_forward(model, compiled, ckpt_layers)


def objective(model, states, ref_states, batch, beta, chunk, window_weight=None):
    """Backpropagate chunked FP32 logits through a single whole-pack hidden-state graph."""
    import torch
    from torch.nn import functional as F

    assert not model.lm_head.weight.requires_grad
    active = states[0, :-1].index_select(0, batch.idx)
    if beta:
        assert ref_states.shape == active.shape and not ref_states.requires_grad
    stats = active.new_zeros(6, dtype=torch.float32)
    grads = []
    for start in range(0, len(active), chunk):
        sl = slice(start, start + chunk)
        x = active[sl]
        if window_weight is not None:
            x = x.detach().requires_grad_()
        log_p = F.log_softmax(model.lm_head(x).float(), -1)
        ce = -log_p.gather(-1, batch.y[sl, None]).squeeze(-1)
        weighted = (ce * batch.weights[sl]).sum()
        loss = weighted
        if beta:
            idx = batch.kl_mask[sl].nonzero(as_tuple=True)[0]
            if idx.numel():
                with torch.no_grad():
                    rx = ref_states[sl].index_select(0, idx)
                    log_ref = F.log_softmax(model.lm_head(rx).float(), -1)
                kl = (log_ref.exp() * (log_ref - log_p.index_select(0, idx))).sum()
                loss = weighted + beta * kl
                stats[5] += kl.detach()
                del log_ref, kl
        stats[0] += loss.detach()
        stats[1] += weighted.detach()
        if window_weight is not None:
            grads.append(torch.autograd.grad(loss / window_weight, x)[0])
        else:
            for i in (1, 2, 3):
                stats[1+i] += (ce * (batch.types[sl] == i)).sum()
        del log_p, ce, loss, weighted
    if window_weight is not None:
        active.backward(torch.cat(grads))
    return stats


def validate(net, model, held, progress, args):
    import numpy as np
    import torch
    import plan_model as pm

    pm.set_compiled(model, None)
    model.eval()
    metrics = {}
    with torch.no_grad():
        for kind, packs in held.items():
            progress.update(operation="validation_" + kind)
            total = torch.zeros(6, device="cuda")
            for batch in packs:
                b = batch.cuda()
                ref = reference(net, model, b, args.beta)
                total += objective(model, pm.hidden(model, b), ref, b, args.beta, args.chunk)
                del ref
            loss, ce, mid, close, end, kl = total.tolist()
            denominator = sum(x.denominator for x in packs)
            metrics["val_loss_" + kind] = ce / denominator
            if kind == "duration_weighted":
                counts = np.sum([x.counts for x in packs], axis=0)
                assert min(counts) > 0
                metrics.update(val_loss_mid_section=mid/counts[1], val_loss_close_section=close/counts[2],
                               val_loss_closing_decision=end/counts[3], val_objective=loss/denominator)
                if args.beta:
                    metrics["val_kl_music"] = kl / counts[0]
    assert all(math.isfinite(v) for v in metrics.values())
    return metrics


def checkpoint(net, epoch, args):
    from safetensors import safe_open

    parent = args.out_dir / "checkpoints"
    folder = parent / f".epoch{epoch}.{os.getpid()}.tmp"
    folder.mkdir(parents=True)
    net.save_pretrained(folder, safe_serialization=True, save_embedding_layers=False)
    with safe_open(folder / "adapter_model.safetensors", framework="pt", device="cpu") as f:
        assert len(f.keys()) == 392 and all(".lora_" in k and "nar_" not in k for k in f.keys())
    cfg = read(folder / "adapter_config.json")
    assert (cfg["r"], cfg["lora_alpha"]) == (args.rank, args.alpha)
    folder.rename(parent / f"epoch{epoch}")


def train(args):
    import numpy as np
    import torch
    from torch.utils.tensorboard import SummaryWriter
    import plan_model as pm
    from r4_train_lora import train_forward

    assert torch.cuda.device_count() == 1 and torch.cuda.is_bf16_supported()
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.preferred_blas_library("cublaslt")
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    pm.PACK = args.pack
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    data = read(args.data_dir / "data_summary.json")
    assert data["zero_leakage"] and data["identity_overlap"] == 0 and data["roundtrip_rate"] == 1.
    weights = parse_weights(args.weights)
    with (out / "train_trace.jsonl").open("x") as log, SummaryWriter(str(out / "tensorboard")) as writer:
        progress = Progress("train", 0, "optimizer_steps", path=out / "progress.json")
        songs = [annotate_r5(r, weights) for r in rows(args.data_dir / "train.jsonl")]
        val = list(rows(args.data_dir / "val.jsonl"))
        assert len(songs) == data["train"] and len(val) == data["val"]
        held = {name: batches([annotate_r5(r, weights, vanilla) for r in val], 0, args)
                for name, vanilla in [("duration_weighted", False), ("vanilla", True)]}
        del val
        groups = windows(batches(songs, 1, args), args.target_steps_per_epoch)
        per_epoch = len(groups)
        progress.total = steps = per_epoch * args.epochs
        warmup = max(1, round(.05 * steps))
        net, model, params, audit = setup(args)
        optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=.01, fused=True)
        compiled = torch.compile(pm.DecoderLayer.forward, dynamic=True, fullgraph=True)
        summary = dict(started=utc(), audit=audit, validation=[], epochs=args.epochs, steps=steps,
                       warmup=warmup, learning_rate=args.lr, weight_decay=.01, max_grad_norm=1.,
                       steps_per_epoch=per_epoch, pack=args.pack, precision="bf16", ce="fp32",
                       beta=args.beta, chunk=args.chunk, weights=weights, seed=args.seed,
                       run_name=args.run_name, data_dir=str(args.data_dir), ckpt_layers=args.ckpt_layers,
                       reference="dynamic_gpu" if args.beta else "none",
                       total_vram_gib=torch.cuda.get_device_properties(0).total_memory / 2**30)
        save(out / "training.json", summary)
        step = 0
        for epoch in range(1, args.epochs + 1):
            if epoch > 1:
                groups = windows(batches(songs, epoch, args), per_epoch)
            model.train()
            train_forward(model, compiled, args.ckpt_layers)
            progress.update(operation="compile" if epoch == 1 else "train", epoch=epoch)
            for group in groups:
                started = time.perf_counter()
                step += 1
                lr = (args.lr * step / warmup if step <= warmup else args.lr * .5 * (
                    1 + math.cos(math.pi * (step-warmup) / (steps-warmup))))
                optimizer.param_groups[0]["lr"] = lr
                optimizer.zero_grad(set_to_none=True)
                denominator = sum(b.denominator for b in group)
                loss = torch.zeros((), device="cuda")
                tokens = sum(b.n for b in group)
                for cpu in group:
                    b = cpu.cuda()
                    ref = reference(net, model, b, args.beta, compiled, args.ckpt_layers)
                    loss += objective(model, pm.hidden(model, b), ref, b, args.beta,
                                      args.chunk, denominator)[0]
                    del ref
                norm = torch.nn.utils.clip_grad_norm_(params, 1., foreach=True, error_if_nonfinite=True)
                value, norm = torch.stack([loss / denominator, norm.float()]).tolist()
                if not math.isfinite(value):
                    raise FloatingPointError("non-finite train loss")
                optimizer.step()
                torch.cuda.synchronize()
                wall = time.perf_counter() - started
                metrics = dict(train_loss=value, grad_norm=norm, lr=lr, tok_s=tokens/wall,
                               peak_vram_gib=torch.cuda.max_memory_allocated()/2**30)
                for k, v in metrics.items():
                    writer.add_scalar(k, v, step)
                detail = dict(operation="train", epoch=epoch, step_s=wall, weight_sum=denominator,
                              tokens=tokens, warmup=step <= warmup, rank=0, active_gpus=1, assigned_gpus=1,
                              eager_fallback_count=0, eager_fallback_reasons={}, ungraphed_batches=len(group),
                              capture_skipped={"torch_compile_varlen": len(group)},
                              total_vram_gib=summary["total_vram_gib"], **metrics)
                append(log, dict(utc=utc(), step=step, **detail))
                progress.update(step, **detail)
            metrics = validate(net, model, held, progress, args)
            append(log, dict(epoch=epoch, step=step, utc=utc(), operation="validation", **metrics))
            for k, v in metrics.items():
                writer.add_scalar(k, v, step)
            writer.flush()
            if args.save_every_epoch or epoch == args.epochs:
                checkpoint(net, epoch, args)
            summary["validation"].append(dict(epoch=epoch, step=step, **metrics))
            save(out / "training.json", summary)
            progress.update(step, operation="validation", validation=metrics, **metrics)
        assert step == steps
        summary["finished"] = utc()
        save(out / "training.json", summary)
        progress.update(step, operation="complete")


def self_test(args):
    import sys
    from contextlib import contextmanager
    from importlib.util import find_spec
    from unittest.mock import MagicMock, patch

    import torch

    weights = parse_weights(args.weights)
    kinds = [0, 0, 1, 2, 3, 0]
    original = [0, 1, 1.5, 4, 6, 0]
    assert weight_map(original, kinds, weights) == [0., *weights, 0.]
    assert weight_map(original, kinds, weights, True) == [0., 1., 1., 1., 1., 0.]
    # The CPU-only test also runs without PEFT or a CUDA varlen kernel.
    pm = MagicMock()
    pm.LoraConfig = SimpleNamespace
    if find_spec("peft") is None:
        print("CPU self-test using a mock LoRA config constructor (PEFT unavailable)")
        with patch.dict(sys.modules, plan_model=pm):
            cfg = lora_config(args.rank, args.alpha, args.dropout)
    else:
        cfg = lora_config(args.rank, args.alpha, args.dropout)
    assert (cfg.r, cfg.lora_alpha, cfg.lora_dropout) == (args.rank, args.alpha, args.dropout)
    assert reference(None, None, None, 0.) is None
    head = torch.nn.Linear(2, 2, bias=False).requires_grad_(False)
    head.weight.copy_(torch.eye(2))
    calls = []
    head.register_forward_hook(lambda *_: calls.append(1))
    model = SimpleNamespace(lm_head=head)
    states = torch.tensor([[[0., 0.], [0., math.log(3)], [0., 0.]]], requires_grad=True)
    batch = SimpleNamespace(idx=torch.arange(2), y=torch.arange(2), weights=torch.tensor([1., 2.]))
    stats = objective(model, states, None, batch, 0., 1, 3.)
    assert len(calls) == 2 and stats[5].item() == 0.
    assert math.isclose(stats[0].item(), math.log(2) + 2*math.log(4/3), rel_tol=1e-6)
    torch.testing.assert_close(states.grad[0], torch.tensor([[-1/6, 1/6], [1/6, -1/6], [0., 0.]]))
    events = []
    compiled = object()
    model.training = True
    model.model = SimpleNamespace(layers=[SimpleNamespace(), SimpleNamespace()])
    batch.kl_mask = torch.tensor([False, True])

    @contextmanager
    def disable_adapter():
        assert not torch.is_grad_enabled()
        events.append("off")
        try:
            yield
        finally:
            events.append("on")

    net = SimpleNamespace(disable_adapter=disable_adapter)

    def toggle(m, f):
        assert m is model
        events.append(f)

    pm.set_compiled.side_effect = toggle
    pm.hidden.return_value = torch.tensor([[[3., 0.], [0., 0.], [0., 0.]]])
    with patch.dict(sys.modules, plan_model=pm):
        import r4_train_lora
        with patch.object(r4_train_lora, "pm", pm):
            assert reference(net, model, batch, 0., compiled, 1) is None and not events
            ref = reference(net, model, batch, .05, compiled, 1)
            assert events == [None, "off", "on", compiled]
            assert hasattr(model.model.layers[0], "forward") and not hasattr(model.model.layers[1], "forward")
            events.clear()
            pm.hidden.side_effect = RuntimeError("reference failure")
            try:
                reference(net, model, batch, .05, compiled, 1)
            except RuntimeError as exc:
                assert str(exc) == "reference failure"
            else:
                raise AssertionError("lost reference failure")
            assert events == [None, "off", "on", compiled]
            pm.hidden.side_effect = None
            events.clear()
            model.training = False
            torch.testing.assert_close(reference(net, model, batch, .05), ref)
            assert events == ["off", "on"]

    states.grad = None
    stats = objective(model, states, ref, batch, .05, 1, 3.)
    # Only the second token contributes KL, from uniform to (1/4, 3/4).
    kl = .5 * math.log(4/3)
    ce = math.log(2) + 2 * math.log(4/3)
    assert math.isclose(stats[5].item(), kl, rel_tol=1e-6)
    assert math.isclose(stats[0].item(), ce + .05 * kl, rel_tol=1e-6)
    grad = 1/6 - .05/12
    torch.testing.assert_close(states.grad[0], torch.tensor([[-1/6, 1/6], [grad, -grad], [0., 0.]]))
    print("PASS weights, replay, LoRA arguments, beta=0.0 bypass, beta=0.05 KL, "
          "gradients, compile/adapter ordering, exception restoration and eval")


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-name")
    parser.add_argument("--data-dir", type=Path, default=DATA)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--lr", type=float, default=2.5e-5)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--alpha", type=int, default=32)
    parser.add_argument("--dropout", type=float, default=.05)
    parser.add_argument("--beta", type=float, default=0.)
    parser.add_argument("--weights", default=DEFAULT_WEIGHTS)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--target-steps-per-epoch", type=int, default=0)
    parser.add_argument("--pack", type=int, default=8192)
    parser.add_argument("--chunk", type=int, default=256)
    parser.add_argument("--ckpt-layers", type=int, default=12)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--save-every-epoch", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args(argv)
    if not args.self_test and not args.run_name:
        parser.error("--run-name is required for training")
    if args.run_name:
        if Path(args.run_name).name != args.run_name or args.run_name in (".", ".."):
            parser.error("expected a single run name")
        args.out_dir = args.out_dir or OUT / "runs" / args.run_name
    if (min(args.rank, args.alpha, args.epochs, args.pack, args.chunk) < 1
            or not 0 <= args.dropout < 1 or not 0 <= args.ckpt_layers <= 28
            or not math.isfinite(args.beta) or args.beta < 0 or args.target_steps_per_epoch < 0
            or not math.isfinite(args.lr) or args.lr <= 0):
        parser.error("invalid training parameters")
    parse_weights(args.weights)
    return args


if __name__ == "__main__":
    config = parse_args()
    if config.self_test:
        self_test(config)
    else:
        train(config)
