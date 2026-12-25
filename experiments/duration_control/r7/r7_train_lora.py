"""R7 unclocked all-layer LoRA training with structural Q: tempo, % section, % outro & ABC_END."""
import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np

from r7_common import CLEAN_V7, RUNS, SEED, Progress, append, read, rows, save, utc
from r4_protocol import annotate_r4_for_training, piece, prompt_ids, tokenizer
from r5_train_lora import windows
from r6_train_lora import (
    batches, checkpoint, hidden_split, loss_scales, objective, pack,
    parse_weights, setup, target_regex, train_step, validate, window_totals,
)

DEFAULT_WEIGHTS = "1.0,2.5,4.0,6.0"


def annotate_r7(row, weights, replay_ce_weight=0., replay=None):
    """Strictly unclocked annotation.

    replay=True: native prompt (no [Duration]), all music tokens type=0, kl=1.
    replay=False: [Duration] prompt, native ABC (ZERO clocks):
      - Q: tempo lines -> type=1, kl=0
      - % <section> lines -> type=1 (or type=2 if outro), kl=0
      - ABC_END -> type=3, kl=0
      - all other ABC tokens -> type=0, kl=1
    """
    import duration_planner as dp

    replay = row["replay"] if replay is None else replay
    tok = tokenizer()
    ids, first, original, types, kl = annotate_r4_for_training(
        prompt_ids(row, tok, not replay), row["stripped_abc"], row["target_s"],
        tok=tok, vanilla=True, verify=False)
    assert first > 1 and ids[first - 1] == dp.ABC_START and ids[-1] == dp.ABC_END
    if not replay:
        at_line_start = True
        in_tag = 0
        for p in range(first, len(ids) - 1):
            text = piece(tok, ids[p])
            if at_line_start:
                stripped = text.lstrip(" \t")
                if stripped.startswith("%"):
                    peek = tok.decode(ids[p:min(p + 16, len(ids) - 1)])
                    line = peek.split("\n", 1)[0]
                    in_tag = 2 if "outro" in line.lower() else 1
                elif stripped.startswith("Q:"):
                    in_tag = 1
                elif stripped == "Q":
                    peek = tok.decode(ids[p:min(p + 4, len(ids) - 1)])
                    if peek.lstrip(" \t").startswith("Q:"):
                        in_tag = 1
            if in_tag:
                types[p] = in_tag
                kl[p] = 0
            if "\n" in text:
                at_line_start = text.endswith("\n")
                in_tag = 0
            else:
                at_line_start = False
        types[-1] = 3
        kl[-1] = 0
    w = [0. if not orig else replay_ce_weight if replay else weights[k]
         for orig, k in zip(original, types)]
    return (np.asarray(ids, dtype=np.int64), np.asarray(w, dtype=np.float32),
            np.asarray(types, dtype=np.uint8), np.asarray(kl, dtype=np.bool_))


def train(args):
    import torch
    from torch.utils.tensorboard import SummaryWriter
    import plan_model as pm
    from r4_train_lora import train_forward

    pm.PACK = args.pack
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    data = read(args.data_dir / "data_summary.json")
    assert data["zero_leakage"] and data["identity_overlap"] == 0 and data["roundtrip_rate"] == 1.
    weights = parse_weights(args.weights)
    with (out / "train_trace.jsonl").open("x") as log, SummaryWriter(str(out / "tensorboard")) as writer:
        progress = Progress("train", 0, "optimizer_steps", path=out / "progress.json")
        songs = [annotate_r7(r, weights, args.replay_ce_weight)
                 for r in rows(args.data_dir / "train.jsonl")]
        val = list(rows(args.data_dir / "val.jsonl"))
        assert len(songs) == data["train"] and len(val) == data["val"]
        held = {kind: batches([annotate_r7(r, weights, 1., vanilla) for r in val], 0, args)
                for kind, vanilla in (("duration_weighted", False), ("vanilla", True))}
        groups = windows(batches(songs, 1, args), args.target_steps_per_epoch)
        per_epoch = len(groups)
        progress.total = steps = per_epoch * args.epochs
        warmup = max(1, round(.05 * steps))
        net, model, params, audit = setup(args)
        optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=.01, fused=True)
        compiled = torch.compile(pm.DecoderLayer.forward, dynamic=True, fullgraph=True)
        checkpoint_layers = 12 if args.start_layer < 12 else 0
        summary = dict(
            started=utc(), audit=audit, validation=[], epochs=args.epochs, steps=steps,
            warmup=warmup, learning_rate=args.lr, weight_decay=.01, max_grad_norm=1.,
            steps_per_epoch=per_epoch, pack=args.pack, precision="bf16", ce="fp32",
            beta=args.beta, chunk=args.chunk, weights=weights, seed=args.seed,
            replay_ce_weight=args.replay_ce_weight, run_name=args.run_name,
            data_dir=str(args.data_dir), ckpt_layers=checkpoint_layers,
            unclocked=True, tempo_structural=True,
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
                lr = (args.lr * step / warmup if step <= warmup else args.lr * .5 * (
                    1 + math.cos(math.pi * (step - warmup) / (steps - warmup))))
                optimizer.param_groups[0]["lr"] = lr
                metrics = train_step(net, model, params, optimizer, group, args)
                torch.cuda.synchronize()
                wall = time.perf_counter() - start
                tokens = sum(b.n for b in group)
                metrics.update(lr=lr, tok_s=tokens / wall,
                               peak_vram_gib=torch.cuda.max_memory_allocated() / 2**30)
                for k, v in metrics.items():
                    writer.add_scalar(k, v, step)
                detail = dict(
                    operation="train", epoch=epoch, step_s=wall, tokens=tokens,
                    warmup=step <= warmup, rank=0, active_gpus=1, assigned_gpus=1,
                    eager_fallback_count=0, eager_fallback_reasons={}, ungraphed_batches=len(group),
                    capture_skipped={"torch_compile_varlen": len(group)},
                    total_vram_gib=summary["total_vram_gib"], **metrics,
                )
                append(log, dict(utc=utc(), step=step, **detail))
                progress.update(step, **detail)
            metrics = validate(net, model, held, progress, args)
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
    from r4_train_lora import train_forward

    pm.PACK = args.pack
    songs, length = [], 0
    for row in rows(args.data_dir / "val.jsonl"):
        song = annotate_r7(row, parse_weights(args.weights), replay=False)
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
                p.normal_(std=.001)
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

    def gstats(ga, gb):
        diff = max((x - y).abs().max().item() for x, y in zip(ga, gb))
        cos = F.cosine_similarity(torch.cat([x.flatten() for x in ga]),
                                  torch.cat([y.flatten() for y in gb]), dim=0).item()
        return diff, cos

    split_loss, g_split = run(True)
    full_loss, g_full = run(False)
    diff, cos = gstats(g_split, g_full)
    receipt = dict(
        loss_diff=abs(split_loss - full_loss), max_grad_diff=diff, grad_cos=cos,
        split_loss=split_loss, full_loss=full_loss, tokens=b.n, tensors=len(params),
        beta=args.beta, peak_vram_gib=torch.cuda.max_memory_allocated() / 2**30, **audit,
    )
    if args.start_layer < 12:
        train_forward(model, None, 12)
        ckpt_loss, g_ckpt = run(True)
        cdiff, ccos = gstats(g_ckpt, g_full)
        receipt.update(ckpt_loss_diff=abs(ckpt_loss - full_loss), ckpt_max_grad_diff=cdiff,
                       ckpt_grad_cos=ccos, peak_vram_gib=torch.cuda.max_memory_allocated() / 2**30)
        assert receipt["ckpt_loss_diff"] < 1e-3 and ccos > 0.999 and cdiff < 0.005, receipt
    assert receipt["loss_diff"] < 1e-3 and cos > 0.999 and diff < 0.005, receipt
    print(json.dumps(dict(status="ok", **receipt), allow_nan=False), flush=True)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-name")
    parser.add_argument("--data-dir", type=Path, default=CLEAN_V7)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--start-layer", type=int, choices=range(28), default=0)
    parser.add_argument("--target-scope", choices=("attn", "full"), default="attn")
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--alpha", type=int, default=16)
    parser.add_argument("--dropout", type=float, default=.05)
    parser.add_argument("--lr", type=float, default=6e-5)
    parser.add_argument("--weights", default=DEFAULT_WEIGHTS)
    parser.add_argument("--beta", type=float, default=.08)
    parser.add_argument("--replay-ce-weight", type=float)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--pack", type=int, default=8192)
    parser.add_argument("--chunk", type=int, default=256)
    parser.add_argument("--target-steps-per-epoch", type=int, default=0)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--save-every-epoch", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--parity-check", action="store_true")
    args = parser.parse_args(argv)
    if not args.parity_check:
        if not args.run_name or Path(args.run_name).name != args.run_name or args.run_name in (".", ".."):
            parser.error("training requires a single run name")
        args.out_dir = args.out_dir or RUNS / args.run_name
    if args.replay_ce_weight is None:
        args.replay_ce_weight = 0. if args.beta > 0 else .35
    if (min(args.rank, args.alpha, args.epochs, args.pack, args.chunk) < 1
            or not 0 <= args.dropout < 1 or args.target_steps_per_epoch < 0
            or not math.isfinite(args.lr) or args.lr <= 0
            or any(not math.isfinite(x) or x < 0 for x in (args.beta, args.replay_ce_weight))):
        parser.error("invalid training parameters")
    parse_weights(args.weights)
    return args


def main(args):
    import torch
    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise RuntimeError("R7 requires exactly one visible BF16-capable GPU")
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
