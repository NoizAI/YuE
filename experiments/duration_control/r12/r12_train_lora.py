"""R12 LoRA trainer with `% [end=XXs]` syntax, EOS probe, parity check, and val roundtrip gate."""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path
from types import MethodType

import numpy as np

import r12_common  # noqa: F401
from r12_common import CLEAN_V11, RUNS, SEED, Progress, append, read, rows, save, utc
from r12_protocol import annotate_r12
from r4_protocol import tokenizer
from r5_train_lora import windows
from r6_train_lora import (
    batches,
    checkpoint,
    hidden_split,
    loss_scales,
    objective,
    pack,
    parse_weights,
    setup,
    train_step,
    validate,
)

DEFAULT_WEIGHTS = "1.0,3.0,5.0,6.0"


def probe_eos_0s(model, val_batches):
    """Measure mean P(ABC_END) on the final causal state right before ABC_END (after % [end=0s])."""
    import torch
    import plan_model as pm
    import duration_planner as dp

    attns = [layer.self_attn for layer in model.model.layers]
    original = [a.forward for a in attns]
    probs = []
    try:
        for a in attns:
            a.forward = MethodType(pm.attention, a)
        with torch.inference_mode():
            for cpu in val_batches:
                batch = cpu.cuda()
                hidden = pm.hidden(model, batch)[0]
                logits = model.lm_head(hidden.index_select(0, batch.cu[1:] - 2))
                probs.append(logits.float().softmax(-1)[:, dp.ABC_END])
            values = torch.cat(probs).tolist()
    finally:
        for a, f in zip(attns, original):
            a.forward = f
    return float(sum(values) / max(1, len(values)))


def verify_val_roundtrip(args):
    tok = tokenizer()
    weights = parse_weights(args.weights)
    val_rows = list(rows(args.data_dir / "val.jsonl"))
    n_left = 0
    n_end = 0
    n_replay = 0
    for idx, row in enumerate(val_rows):
        ids, w, types, kl = annotate_r12(
            row, weights, replay_ce_weight=0.0,
            clocked=True, replay=bool(row.get("replay", False)),
            natural_end_weight=1.0, verify=True,
        )
        text = tok.decode(ids.tolist())
        lc = text.count("[left=")
        ec = text.count("[end=")
        n_left += lc
        n_end += ec
        if row.get("replay", False):
            n_replay += 1
        elif ec == 0:
            raise AssertionError(f"val row {idx} ({row.get('id')}) missing % [end=XXs] cue")
    receipt = dict(
        status="ok",
        val_rows=len(val_rows),
        replay_rows=n_replay,
        left_cues=n_left,
        end_cues=n_end,
    )
    print(json.dumps(receipt, allow_nan=False), flush=True)


def train(args):
    import torch
    from torch.utils.tensorboard import SummaryWriter
    import plan_model as pm
    from r4_train_lora import train_forward

    pm.PACK = args.pack
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    data = read(args.data_dir / "data_summary.json")
    assert data["zero_leakage"] and data["identity_overlap"] == 0 and data["roundtrip_rate"] == 1.0
    assert data["aligned_abc_end_count"] == 0 and data["sec_after_outro_count"] == 0
    weights = parse_weights(args.weights)

    with (out / "train_trace.jsonl").open("x") as log, SummaryWriter(str(out / "tensorboard")) as writer:
        progress = Progress("train", 0, "optimizer_steps", path=out / "progress.json")
        songs = [
            annotate_r12(
                r,
                weights,
                replay_ce_weight=args.replay_ce_weight,
                clocked=args.clocked,
                natural_end_weight=args.natural_end_weight,
                verify=False,
            )
            for r in rows(args.data_dir / "train.jsonl")
        ]
        val = list(rows(args.data_dir / "val.jsonl"))
        assert len(songs) == data["train"] and len(val) == data["val"]
        held = {
            kind: batches(
                [
                    annotate_r12(
                        r, weights, replay_ce_weight=1.0, clocked=args.clocked,
                        replay=vanilla, natural_end_weight=1.0, verify=False,
                    )
                    for r in val
                ],
                0,
                args,
            )
            for kind, vanilla in (("duration_weighted", False), ("vanilla", True))
        }
        groups = windows(batches(songs, 1, args), args.target_steps_per_epoch)
        per_epoch = len(groups)
        progress.total = steps = per_epoch * args.epochs
        warmup = max(1, round(0.05 * steps))
        net, model, params, audit = setup(args)
        optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01, fused=True)
        compiled = torch.compile(pm.DecoderLayer.forward, dynamic=True, fullgraph=True)
        checkpoint_layers = 12 if args.start_layer < 12 else 0
        summary = dict(
            started=utc(),
            audit=audit,
            validation=[],
            epochs=args.epochs,
            steps=steps,
            warmup=warmup,
            learning_rate=args.lr,
            weight_decay=0.01,
            max_grad_norm=1.0,
            steps_per_epoch=per_epoch,
            pack=args.pack,
            precision="bf16",
            ce="fp32",
            beta=args.beta,
            chunk=args.chunk,
            weights=weights,
            natural_end_weight=args.natural_end_weight,
            seed=args.seed,
            replay_ce_weight=args.replay_ce_weight,
            run_name=args.run_name,
            data_dir=str(args.data_dir),
            ckpt_layers=checkpoint_layers,
            clocked=bool(args.clocked),
            unclocked=not args.clocked,
            closing_syntax="end" if args.clocked else "none",
            total_vram_gib=torch.cuda.get_device_properties(0).total_memory / 2**30,
            **audit,
        )
        save(out / "training.json", summary)
        step = 0
        for epoch in range(1, args.epochs + 1):
            if epoch > 1:
                groups = windows(batches(songs, epoch, args), per_epoch)
            model.train()
            train_forward(model, compiled, checkpoint_layers)
            progress.update(operation="compile" if epoch == 1 else "train", epoch=epoch)
            for group in groups:
                start = time.perf_counter()
                step += 1
                lr = (
                    args.lr * step / warmup
                    if step <= warmup
                    else args.lr * 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, steps - warmup)))
                )
                optimizer.param_groups[0]["lr"] = lr
                metrics = train_step(net, model, params, optimizer, group, args)
                torch.cuda.synchronize()
                wall = time.perf_counter() - start
                tokens = sum(b.n for b in group)
                metrics.update(lr=lr, tok_s=tokens / wall, peak_vram_gib=torch.cuda.max_memory_allocated() / 2**30)
                for k, v in metrics.items():
                    writer.add_scalar(k, v, step)
                detail = dict(operation="train", epoch=epoch, step_s=wall, tokens=tokens, warmup=step <= warmup, **metrics)
                append(log, dict(utc=utc(), step=step, **detail))
                progress.update(step, **detail)
            metrics = validate(net, model, held, progress, args)
            if args.clocked:
                metrics["val_p_abc_end_0s"] = probe_eos_0s(model, held["duration_weighted"])
            append(log, dict(epoch=epoch, step=step, utc=utc(), operation="validation", **metrics))
            for k, v in metrics.items():
                if v is not None:
                    writer.add_scalar(k, v, step)
            writer.flush()
            if args.save_every_epoch or epoch == args.epochs:
                checkpoint(net, epoch, args, audit)
            summary["validation"].append(dict(epoch=epoch, step=step, **metrics))
            save(out / "training.json", summary)
            progress.update(step, operation="validation", **metrics)
        assert step == steps
        summary["finished"] = utc()
        save(out / "training.json", summary)
        progress.update(step, operation="complete")


def parity_check(args):
    import torch
    import torch.nn.functional as F
    import plan_model as pm

    pm.PACK = args.pack
    songs, length = [], 0
    for row in rows(args.data_dir / "val.jsonl"):
        song = annotate_r12(
            row, parse_weights(args.weights), replay_ce_weight=0.0,
            clocked=args.clocked, replay=False, natural_end_weight=args.natural_end_weight, verify=True,
        )
        if length + len(song[0]) > args.pack:
            break
        songs.append(song)
        length += len(song[0])
    if not songs:
        raise ValueError("parity pack cannot hold even one validation song")
    b = pack(songs).cuda()
    assert b.denominator > 0 and b.kl_count > 0
    scales = loss_scales(args.beta, b.denominator, b.kl_count)
    net, model, params, audit = setup(args)
    model.eval()
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.requires_grad and ".lora_B." in name:
                p.normal_(std=0.001)
    torch.cuda.reset_peak_memory_stats()

    def run(split):
        net.zero_grad(set_to_none=True)
        if split:
            active, ref = hidden_split(net, model, b, scales[1] > 0)
        else:
            ref = None
            if scales[1] > 0:
                with torch.no_grad(), net.disable_adapter():
                    ref = pm.hidden(model, b)[0, :-1].index_select(0, b.idx)
            active = pm.hidden(model, b)[0, :-1].index_select(0, b.idx)
        sums = objective(model, active, ref, b, args.chunk, scales)
        assert all(p.grad is not None for p in params)
        return (sums[0] * scales[0] + sums[1] * scales[1]).item(), [p.grad.detach().clone().float() for p in params]

    split_loss, g_split = run(True)
    full_loss, g_full = run(False)
    diff = max((x - y).abs().max().item() for x, y in zip(g_split, g_full))
    cos = F.cosine_similarity(torch.cat([x.flatten() for x in g_split]), torch.cat([y.flatten() for y in g_full]), dim=0).item()
    receipt = dict(
        loss_diff=abs(split_loss - full_loss),
        max_grad_diff=diff,
        grad_cos=cos,
        clocked=bool(args.clocked),
        songs=len(songs),
        tokens=b.n,
        tensors=len(params),
        peak_vram_gib=torch.cuda.max_memory_allocated() / 2**30,
        **audit,
    )
    assert receipt["loss_diff"] < 1e-3 and cos > 0.999 and diff < 0.005, receipt
    print(json.dumps(dict(status="ok", **receipt), allow_nan=False), flush=True)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-name")
    p.add_argument("--data-dir", type=Path, default=CLEAN_V11)
    p.add_argument("--out-dir", type=Path)
    p.add_argument("--start-layer", type=int, choices=range(28), default=0)
    p.add_argument("--target-scope", choices=("attn", "full"), default="full")
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--alpha", type=int, default=32)
    p.add_argument("--dropout", type=float, default=0.05)
    p.add_argument("--lr", type=float, default=2.0e-4)
    p.add_argument("--weights", default=DEFAULT_WEIGHTS)
    p.add_argument("--beta", type=float, default=0.15)
    p.add_argument("--natural-end-weight", type=float, default=1.0)
    p.add_argument("--replay-ce-weight", type=float, default=0.0)
    p.add_argument("--clocked", action="store_true")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--pack", type=int, default=8192)
    p.add_argument("--chunk", type=int, default=256)
    p.add_argument("--target-steps-per-epoch", type=int, default=0)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--save-every-epoch", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--parity-check", action="store_true")
    p.add_argument("--verify-val-roundtrip", action="store_true")
    args = p.parse_args(argv)
    if not (args.parity_check or args.verify_val_roundtrip):
        if not args.run_name or Path(args.run_name).name != args.run_name or args.run_name in (".", ".."):
            p.error("training requires a single run name")
        args.out_dir = args.out_dir or RUNS / args.run_name
    parse_weights(args.weights)
    return args


def main(args):
    if args.verify_val_roundtrip:
        verify_val_roundtrip(args)
        return
    import torch

    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise RuntimeError("R12 requires one visible BF16-capable GPU")
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.preferred_blas_library("cublaslt")
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    if args.parity_check:
        parity_check(args)
    else:
        train(args)


if __name__ == "__main__":
    main(parse_args())
