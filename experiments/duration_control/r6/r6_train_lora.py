"""AR-only structural LoRA with one frozen prefix and two window-normalized losses."""
import argparse
import json
import math
import os
import random
import re
import time
from pathlib import Path
from types import MethodType, SimpleNamespace

import numpy as np

from r6_common import CLEAN_MIX_SRC, DATA, RUNS, SEED, Progress, append, read, rows, save, utc
from r4_protocol import annotate_r4_for_training, piece, prompt_ids, tokenizer
from r5_train_lora import windows

DEFAULT_WEIGHTS = "0.0,1.5,4.0,8.0"


def parse_weights(text):
    values = tuple(map(float, text.split(",")))
    if (len(values) != 4 or not all(map(math.isfinite, values))
            or values[0] < 0 or min(values[1:]) <= 0):
        raise ValueError("expected a nonnegative note weight and three positive structural weights")
    return values


def weight_map(original, types, weights, replay=False, replay_ce_weight=0.0):
    if len(original) != len(types):
        raise ValueError("unmatched token weights and types")
    return [0. if not w else replay_ce_weight if replay else weights[k]
            for w, k in zip(original, types)]


def annotate_r6(row, weights, replay_ce_weight=0., replay=None, unclocked=False):
    import duration_planner as dp

    replay = row["replay"] if replay is None else replay
    tok = tokenizer()
    if not replay and unclocked:
        ids, first, original, types, kl = annotate_r4_for_training(
            prompt_ids(row, tok, True), row["stripped_abc"], row["target_s"],
            tok=tok, vanilla=True, verify=False)
        assert first > 1 and ids[first-1] == dp.ABC_START and ids[-1] == dp.ABC_END
        at_line_start = True
        in_section = 0
        for p in range(first, len(ids) - 1):
            text = piece(tok, ids[p])
            if at_line_start and text.startswith("%"):
                peek = tok.decode(ids[p:min(p + 16, len(ids) - 1)])
                line = peek.split("\n", 1)[0]
                in_section = 2 if "outro" in line.lower() else 1
            if in_section:
                types[p] = in_section
                kl[p] = 0
            if "\n" in text:
                at_line_start = text.endswith("\n")
                in_section = 0
            else:
                at_line_start = False
        types[-1] = 3
        kl[-1] = 0
    else:
        ids, first, original, types, kl = annotate_r4_for_training(
            prompt_ids(row, tok, not replay), row["stripped_abc"], row["target_s"],
            tok=tok, vanilla=replay, verify=False)
        assert first > 1 and ids[first-1] == dp.ABC_START and ids[-1] == dp.ABC_END
        if not replay:
            # Tag tokens immediately after forced clocks or section headers as structural (no OOD Base KL).
            after_clock = 0
            for p in range(first, len(ids)):
                if original[p] == 0.:
                    after_clock = 2
                elif types[p] > 0:
                    kl[p] = 0
                    if types[p] in (1, 2):
                        after_clock = max(after_clock, 1)
                elif after_clock > 0:
                    types[p] = 1
                    kl[p] = 0
                    after_clock -= 1
    # R4 derives KL from its original weights, before CE can zero out type 0.
    w = weight_map(original, types, weights, replay, replay_ce_weight)
    return (np.asarray(ids, dtype=np.int64), np.asarray(w, dtype=np.float32),
            np.asarray(types, dtype=np.uint8), np.asarray(kl, dtype=np.bool_))


def target_regex(start_layer=16, target_scope="attn"):
    if not 0 <= start_layer < 28 or target_scope not in ("attn", "full"):
        raise ValueError("invalid target range or scope")
    layers = "|".join(str(i) for i in range(start_layer, 28))
    attn = r"self_attn\.(?:q_proj|k_proj|v_proj|o_proj)"
    scope = attn if target_scope == "attn" else rf"(?:{attn}|mlp\.(?:gate_proj|up_proj|down_proj))"
    return rf"^model\.layers\.(?:{layers})\.{scope}$"


def setup(args):
    import torch
    import duration_planner as dp
    import plan_model as pm

    model = pm.YuE2ForCausalLM.from_pretrained(str(dp.MODEL), dtype=torch.bfloat16,
                                               local_files_only=True)
    model.config.use_cache = False
    model.r6_start_layer = args.start_layer
    target = target_regex(args.start_layer, args.target_scope)
    matched = {n for n, _ in model.named_modules() if re.fullmatch(target, n)}
    assert len(model.model.layers) == 28
    assert len(matched) == (4 if args.target_scope == "attn" else 7) * (28 - args.start_layer)
    cfg = pm.LoraConfig(r=args.rank, lora_alpha=args.alpha, lora_dropout=args.dropout,
                        target_modules=target, bias="none", task_type=pm.TaskType.CAUSAL_LM)
    net = pm.get_peft_model(model, cfg, autocast_adapter_dtype=False)
    assert net.get_base_model() is model and not model.is_gradient_checkpointing
    # As in plan_model, keep NAR and unused audio modules frozen on the host.
    for part in (model.model.embed_tokens, model.model.norm, model.lm_head):
        part.cuda()
    for layer in model.model.layers:
        for name, part in layer.named_children():
            if not name.startswith("nar_"):
                part.cuda()
        layer.self_attn.forward = MethodType(pm.attention, layer.self_attn)
    assert matched == {n for n, m in model.named_modules() if hasattr(m, "lora_A")}
    expected = {f"{n}.lora_{ab}.default.weight" for n in matched for ab in "AB"}
    params = {n: p for n, p in model.named_parameters() if p.requires_grad}
    assert set(params) == expected and all("nar_" not in k for k in params)
    assert all(p.is_cuda and p.dtype == torch.bfloat16 for p in params.values())
    audit = dict(target_modules=target, matched_ar=len(matched), matched_nar=0,
                 trainable_params=sum(p.numel() for p in params.values()),
                 rank=args.rank, alpha=args.alpha, dropout=args.dropout,
                 start_layer=args.start_layer, target_scope=args.target_scope)
    return net, model, list(params.values()), audit


class Pack(SimpleNamespace):
    """Prepare all causal indices and counts on CPU, including KL-only targets."""

    def cuda(self):
        import torch
        return SimpleNamespace(**{k: torch.from_numpy(v).cuda(non_blocking=True)
                                  if isinstance(v, np.ndarray) else v for k, v in vars(self).items()})


def pack(songs):
    ids, weights, types, kl = map(np.concatenate, zip(*songs))
    lengths = [len(s[0]) for s in songs]
    cu = np.cumsum([0, *lengths], dtype=np.int32)
    positions = np.concatenate([np.arange(n, dtype=np.int64) for n in lengths])
    kl = kl.astype(np.bool_, copy=False)
    active = (weights > 0) | kl
    if np.any(active[cu[:-1]]) or np.any(kl & (types != 0)):
        raise ValueError("cross-song target or structural KL in R4 annotation")
    idx = np.flatnonzero(active[1:])
    pos = idx + 1
    return Pack(ids=ids[None], positions=positions[None], cu=cu, idx=idx, y=ids[pos],
                longest=max(lengths), n=len(ids), weights=weights[pos], types=types[pos],
                denominator=float(weights[pos].sum(dtype=np.float64)), kl_mask=kl[pos],
                kl_count=int(kl[pos].sum()), counts=tuple(np.bincount(types[pos], minlength=4)))


def batches(items, epoch, args):
    """Same seeded first-fit decreasing whole-song packing as R5."""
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


def blocks(model, x, b, start, end):
    cos, sin = b.rotary
    for i in range(start, end):
        x = model.model.layers[i](x, cos, sin, None, layer_idx=i, attention_mask=b.cu,
                                  ar_mask=None, cache_position=None)
    return x


def prefix_hidden(model, b):
    import torch
    with torch.no_grad():
        x = model.model.embed_tokens(b.ids)
        b.rotary = model.model.rotary_emb(b.positions)
        return blocks(model, x, b, 0, model.r6_start_layer)


def suffix_hidden(model, h_mid, b, start_layer):
    return model.model.norm(blocks(model, h_mid, b, start_layer, 28))


def hidden_split(net, model, b, need_ref):
    import torch
    start = model.r6_start_layer
    mid = prefix_hidden(model, b)
    ref = None
    if need_ref and b.kl_count:
        with torch.no_grad(), net.disable_adapter():
            ref = suffix_hidden(model, mid, b, start)[0, :-1].index_select(0, b.idx)
    active = suffix_hidden(model, mid.detach(), b, start)[0, :-1].index_select(0, b.idx)
    return active, ref


def window_totals(group):
    return sum(b.denominator for b in group), sum(b.kl_count for b in group)


def loss_scales(beta, window_weight, kl_window_count):
    return (1. / window_weight if window_weight > 0 else 0.,
            beta / kl_window_count if beta > 0 and kl_window_count > 0 else 0.)


def objective(model, active, ref, b, chunk, scales=None):
    """Chunk FP32 head logits, then backpropagate once through the active suffix.

    Stats are unnormalized sums of CE, KL(Base || active), and CE for classes 1..3.
    Training uses the two optimizer-window scales. Validation always supplies a
    reference, regardless of the training beta.
    """
    import torch
    from torch.nn import functional as F

    assert not model.lm_head.weight.requires_grad
    training = scales is not None
    stats = active.new_zeros(5, dtype=torch.float32)
    grads = []
    for start in range(0, len(active), chunk):
        sl = slice(start, start + chunk)
        x = active[sl]
        if training:
            x = x.detach().requires_grad_()
        log_p = F.log_softmax(model.lm_head(x).float(), dim=-1)
        ce = -log_p.gather(1, b.y[sl, None]).squeeze(1)
        weighted = (ce * b.weights[sl]).sum()
        stats[0] += weighted.detach()
        if training:
            term = weighted * scales[0]
        else:
            for k in (1, 2, 3):
                stats[k+1] += (ce * (b.types[sl] == k)).sum()
        if ref is not None:
            with torch.no_grad():
                log_ref = F.log_softmax(model.lm_head(ref[sl]).float(), dim=-1)
            per_token = (log_ref.exp() * (log_ref - log_p)).sum(-1)
            kl = per_token.masked_fill(~b.kl_mask[sl], 0.).sum()
            stats[1] += kl.detach()
            if training:
                term = term + kl * scales[1]
            del log_ref, per_token, kl
        if training:
            grads.append(torch.autograd.grad(term, x)[0])
            del term
        del log_p, ce, weighted
    if grads:
        active.backward(torch.cat(grads))
    return stats


def validate(net, model, held, progress, args):
    import torch
    import plan_model as pm

    pm.set_compiled(model, None)
    model.eval()
    metrics = {}
    with torch.no_grad():
        for kind, packs in held.items():
            progress.update(operation="validation_" + kind)
            total = torch.zeros(5, device="cuda")
            for cpu in packs:
                b = cpu.cuda()
                active, ref = hidden_split(net, model, b, need_ref=True)
                total += objective(model, active, ref, b, args.chunk)
                del active, ref
            ce, kl, mid, close, end = total.tolist()
            weight, n_kl = window_totals(packs)
            if weight <= 0 or n_kl <= 0:
                raise ValueError(f"empty validation denominator in {kind}")
            metrics["val_loss_" + kind] = ce / weight
            metrics["val_kl_music_" + kind] = kl / n_kl
            if kind == "duration_weighted":
                counts = np.sum([b.counts for b in packs], axis=0).tolist()
                if counts[0] <= 0 or counts[3] <= 0:
                    raise ValueError("missing required validation token class")
                metrics.update(
                    val_loss_mid_section=mid/counts[1] if counts[1] else None,
                    val_loss_close_section=close/counts[2] if counts[2] else None,
                    val_loss_closing_decision=end/counts[3],
                    val_kl_music=kl/n_kl,
                    val_objective=ce/weight + args.beta*kl/n_kl)
    if not all(v is None or math.isfinite(v) for v in metrics.values()):
        raise FloatingPointError("non-finite validation metric")
    return metrics


def checkpoint(net, epoch, args, audit):
    from safetensors import safe_open

    parent = args.out_dir / "checkpoints"
    folder = parent / f".epoch{epoch}.{os.getpid()}.tmp"
    folder.mkdir(parents=True)
    net.save_pretrained(folder, safe_serialization=True, save_embedding_layers=False)
    with safe_open(folder / "adapter_model.safetensors", framework="pt", device="cpu") as f:
        assert len(f.keys()) == 2 * audit["matched_ar"]
        assert all(".lora_" in k and "nar_" not in k for k in f.keys())
    cfg = read(folder / "adapter_config.json")
    assert (cfg["r"], cfg["lora_alpha"], cfg["target_modules"]) == (
        args.rank, args.alpha, audit["target_modules"])
    folder.rename(parent / f"epoch{epoch}")


def train_step(net, model, params, optimizer, group, args):
    import torch

    optimizer.zero_grad(set_to_none=True)
    weight, count = window_totals(group)
    scales = loss_scales(args.beta, weight, count)
    sums = torch.zeros(5, device="cuda")
    for cpu in group:
        if cpu.denominator == 0 and (not scales[1] or not cpu.kl_count):
            continue
        b = cpu.cuda()
        active, ref = hidden_split(net, model, b, need_ref=scales[1] > 0)
        sums += objective(model, active, ref, b, args.chunk, scales)
        del active, ref
    norm = torch.nn.utils.clip_grad_norm_(params, 1., foreach=True, error_if_nonfinite=True)
    ce, kl, grad_norm = torch.stack([sums[0], sums[1], norm.float().to(sums.device)]).tolist()
    value = ce * scales[0] + kl * scales[1]
    if not math.isfinite(value):
        raise FloatingPointError("non-finite train loss")
    if any(scales):
        optimizer.step()
    return dict(train_loss=value, train_ce=ce*scales[0], weighted_kl=kl*scales[1],
                grad_norm=grad_norm, weight_sum=weight, kl_window_count=count)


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
        songs = [annotate_r6(r, weights, args.replay_ce_weight, unclocked=args.unclocked)
                 for r in rows(args.data_dir / "train.jsonl")]
        val = list(rows(args.data_dir / "val.jsonl"))
        assert len(songs) == data["train"] and len(val) == data["val"]
        # Vanilla validation is ordinary unweighted CE, independent of replay training strength.
        held = {kind: batches([annotate_r6(r, weights, 1., vanilla, unclocked=args.unclocked) for r in val], 0, args)
                for kind, vanilla in (("duration_weighted", False), ("vanilla", True))}
        groups = windows(batches(songs, 1, args), args.target_steps_per_epoch)
        per_epoch = len(groups)
        progress.total = steps = per_epoch * args.epochs
        warmup = max(1, round(.05 * steps))
        net, model, params, audit = setup(args)
        optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=.01, fused=True)
        compiled = torch.compile(pm.DecoderLayer.forward, dynamic=True, fullgraph=True)
        # R5 checkpoints the first 12 blocks. A frozen prefix needs no recomputation.
        checkpoint_layers = 12 if args.start_layer < 12 else 0
        summary = dict(started=utc(), audit=audit, validation=[], epochs=args.epochs, steps=steps,
                       warmup=warmup, learning_rate=args.lr, weight_decay=.01, max_grad_norm=1.,
                       steps_per_epoch=per_epoch, pack=args.pack, precision="bf16", ce="fp32",
                       beta=args.beta, chunk=args.chunk, weights=weights, seed=args.seed,
                       replay_ce_weight=args.replay_ce_weight, run_name=args.run_name,
                       data_dir=str(args.data_dir), ckpt_layers=checkpoint_layers,
                       unclocked=args.unclocked,
                       total_vram_gib=torch.cuda.get_device_properties(0).total_memory / 2**30,
                       **audit)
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
                    1 + math.cos(math.pi * (step-warmup) / (steps-warmup))))
                optimizer.param_groups[0]["lr"] = lr
                metrics = train_step(net, model, params, optimizer, group, args)
                torch.cuda.synchronize()
                wall = time.perf_counter() - start
                tokens = sum(b.n for b in group)
                metrics.update(lr=lr, tok_s=tokens/wall,
                               peak_vram_gib=torch.cuda.max_memory_allocated()/2**30)
                for k, v in metrics.items():
                    writer.add_scalar(k, v, step)
                detail = dict(operation="train", epoch=epoch, step_s=wall, tokens=tokens,
                              warmup=step <= warmup, rank=0, active_gpus=1, assigned_gpus=1,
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
                checkpoint(net, epoch, args, audit)
            summary["validation"].append(dict(epoch=epoch, step=step, **metrics))
            save(out / "training.json", summary)
            progress.update(step, operation="validation", **metrics)
        assert step == steps
        summary["finished"] = utc()
        save(out / "training.json", summary)
        progress.update(step, operation="complete")


def parity_check(args):
    """Compare split and native whole-backbone passes on one real validation pack."""
    import torch
    import plan_model as pm
    from r4_train_lora import train_forward

    pm.PACK = args.pack
    songs, length = [], 0
    for row in rows(CLEAN_MIX_SRC / "val.jsonl"):
        song = annotate_r6(row, parse_weights(args.weights), replay=False, unclocked=args.unclocked)
        if length + len(song[0]) > args.pack:
            break
        songs.append(song)
        length += len(song[0])
    if not songs:
        raise ValueError("parity pack cannot hold even one whole validation song")
    b = pack(songs).cuda()
    assert b.denominator > 0 and b.kl_count > 0
    scales = loss_scales(args.beta, b.denominator, b.kl_count)
    net, model, params, audit = setup(args)
    model.eval()  # Disable dropout in both paths, keep active adapter gradients.
    # A fresh LoRA has B=0, which would make both KL and the A gradients trivial.
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.requires_grad and ".lora_B." in name:
                p.normal_(std=.001)
    torch.cuda.reset_peak_memory_stats()

    def run(split):
        net.zero_grad(set_to_none=True)
        if split:
            active, ref = hidden_split(net, model, b, True)
        else:
            with torch.no_grad(), net.disable_adapter():
                ref = pm.hidden(model, b)[0, :-1].index_select(0, b.idx)
            active = pm.hidden(model, b)[0, :-1].index_select(0, b.idx)
        sums = objective(model, active, ref, b, args.chunk, scales)
        assert all(p.grad is not None for p in params)
        return (sums[0] * scales[0] + sums[1] * scales[1]).item()

    split_loss = run(True)
    grads = [p.grad.detach().clone() for p in params]
    full_loss = run(False)
    diff = torch.stack([(p.grad.float() - g.float()).abs().max()
                        for p, g in zip(params, grads)]).max().item()
    receipt = dict(loss_diff=abs(split_loss - full_loss), max_grad_diff=diff, split_loss=split_loss,
                   full_loss=full_loss, tokens=b.n, tensors=len(params), beta=args.beta,
                   unclocked=args.unclocked, peak_vram_gib=torch.cuda.max_memory_allocated()/2**30, **audit)
    if args.start_layer < 12:
        train_forward(model, None, 12)
        ckpt_loss = run(True)
        ckpt_diff = torch.stack([(p.grad.float() - g.float()).abs().max()
                                 for p, g in zip(params, grads)]).max().item()
        receipt["ckpt_loss_diff"] = abs(ckpt_loss - full_loss)
        receipt["ckpt_max_grad_diff"] = ckpt_diff
        receipt["peak_vram_gib"] = torch.cuda.max_memory_allocated()/2**30
        assert receipt["ckpt_loss_diff"] < 1e-3 and ckpt_diff < 1e-3, receipt
    assert receipt["loss_diff"] < 1e-3 and diff < 1e-3, receipt
    print(json.dumps(dict(status="ok", **receipt), allow_nan=False), flush=True)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-name")
    parser.add_argument("--data-dir", type=Path, default=DATA / "clean_bo6")
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--start-layer", type=int, choices=range(28), default=16)
    parser.add_argument("--target-scope", choices=("attn", "full"), default="attn")
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--alpha", type=int, default=16)
    parser.add_argument("--dropout", type=float, default=.05)
    parser.add_argument("--lr", type=float, default=4e-5)
    parser.add_argument("--weights", default=DEFAULT_WEIGHTS)
    parser.add_argument("--beta", type=float, default=.25)
    parser.add_argument("--replay-ce-weight", type=float)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--pack", type=int, default=8192)
    parser.add_argument("--chunk", type=int, default=256)
    parser.add_argument("--target-steps-per-epoch", type=int, default=0)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--save-every-epoch", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--unclocked", action="store_true")
    parser.add_argument("--parity-check", action="store_true")
    args = parser.parse_args(argv)
    if not args.parity_check:
        if not args.run_name or Path(args.run_name).name != args.run_name or args.run_name in (".", ".."):
            parser.error("training requires a single run name")
        args.out_dir = args.out_dir or RUNS / args.run_name
    if args.replay_ce_weight is None:
        args.replay_ce_weight = 0. if args.beta > 0 else .25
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
        raise RuntimeError("R6 requires exactly one visible BF16-capable GPU")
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
