"""
train.py - the training loop.

    # tiny smoke run on CPU
    python train.py --device cpu --n_layer 2 --n_head 2 --n_embd 128 \
        --block_size 64 --batch_size 16 --max_iters 50 --eval_interval 25

    # a real run (GPU)
    python train.py --device cuda --compile --max_iters 5000

    # with the Muon optimizer (see optim.py)
    python train.py --device cuda --muon --max_iters 5000

Reads ./data/{train,val}.bin and ./data/meta.json (run prepare_data.py first).
Saves the best checkpoint to ./out/ckpt.pt.
"""

import argparse
import datetime
import math
import os
import json
import time
from contextlib import nullcontext

import numpy as np
import torch

from model import GPT, GPTConfig
from optim import build_optimizers


def parse_args():
    ap = argparse.ArgumentParser()
    # data / io
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--out_dir", default="out")
    # model
    ap.add_argument("--block_size", type=int, default=256)
    ap.add_argument("--n_layer", type=int, default=6)
    ap.add_argument("--n_head", type=int, default=6)
    ap.add_argument("--n_embd", type=int, default=384)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--pos_emb", choices=["learned", "rope"], default="learned")
    ap.add_argument("--norm", choices=["layernorm", "rmsnorm"], default="layernorm")
    ap.add_argument("--activation", choices=["gelu", "relu2", "swiglu"], default="gelu")
    ap.add_argument("--qk_norm", action="store_true")
    ap.add_argument("--attn_impl", choices=["flash", "manual"], default="flash")
    ap.add_argument("--n_kv_head", type=int, default=0)
    ap.add_argument("--attention_sinks", action="store_true")
    ap.add_argument("--sliding_window", type=int, default=0)
    ap.add_argument("--rope_yarn", action="store_true")
    ap.add_argument("--moe", action="store_true")
    ap.add_argument("--n_expert", type=int, default=0)
    ap.add_argument("--moe_top_k", type=int, default=2)
    # optimisation
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--grad_accum", type=int, default=1)
    ap.add_argument("--learning_rate", type=float, default=6e-4, help="AdamW lr")
    ap.add_argument("--muon", action="store_true", help="use Muon for hidden matrices")
    ap.add_argument("--muon_lr", type=float, default=0.02)
    ap.add_argument("--weight_decay", type=float, default=0.1)
    ap.add_argument("--beta1", type=float, default=0.9)
    ap.add_argument("--beta2", type=float, default=0.95)
    ap.add_argument("--grad_clip", type=float, default=1.0)
    ap.add_argument("--max_iters", type=int, default=5000)
    ap.add_argument("--warmup_iters", type=int, default=100)
    ap.add_argument("--lr_decay_iters", type=int, default=0, help="0 -> = max_iters")
    ap.add_argument("--min_lr_frac", type=float, default=0.1)
    # runtime
    ap.add_argument("--eval_interval", type=int, default=250)
    ap.add_argument("--eval_iters", type=int, default=100)
    ap.add_argument("--log_interval", type=int, default=10)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dtype", default=None, choices=[None, "float32", "bfloat16", "float16"])
    ap.add_argument("--compile", action="store_true")
    return ap.parse_args()


def main():
    args = parse_args()
    if args.lr_decay_iters == 0:
        args.lr_decay_iters = args.max_iters

    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device_type = "cuda" if "cuda" in args.device else "cpu"

    # dtype: bf16 on capable GPUs, else float32
    if args.dtype is None:
        args.dtype = (
            "bfloat16"
            if device_type == "cuda" and torch.cuda.is_bf16_supported()
            else "float32"
        )
    ptdtype = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}[args.dtype]
    ctx = nullcontext() if device_type == "cpu" else torch.amp.autocast(device_type="cuda", dtype=ptdtype)
    scaler = torch.amp.GradScaler(enabled=(args.dtype == "float16"))

    #  data 
    with open(os.path.join(args.data_dir, "meta.json")) as f:
        meta = json.load(f)
    vocab_size = meta["vocab_size"]

    def get_batch(split):
        path = os.path.join(args.data_dir, f"{split}.bin")
        data = np.memmap(path, dtype=np.uint16, mode="r")
        ix = torch.randint(len(data) - args.block_size, (args.batch_size,))
        x = torch.stack([torch.from_numpy(data[i:i + args.block_size].astype(np.int64)) for i in ix])
        y = torch.stack([torch.from_numpy(data[i + 1:i + 1 + args.block_size].astype(np.int64)) for i in ix])
        if device_type == "cuda":
            x, y = x.pin_memory().to(args.device, non_blocking=True), y.pin_memory().to(args.device, non_blocking=True)
        else:
            x, y = x.to(args.device), y.to(args.device)
        return x, y

    # model
    cfg = GPTConfig(
        block_size=args.block_size, vocab_size=vocab_size,
        n_layer=args.n_layer, n_head=args.n_head, n_embd=args.n_embd, dropout=args.dropout,
        pos_emb=args.pos_emb, norm=args.norm, activation=args.activation, qk_norm=args.qk_norm,
        attn_impl=args.attn_impl, n_kv_head=args.n_kv_head, attention_sinks=args.attention_sinks,
        sliding_window=args.sliding_window, rope_yarn=args.rope_yarn,
        moe=args.moe, n_expert=args.n_expert, moe_top_k=args.moe_top_k,
    )
    model = GPT(cfg).to(args.device)

    optimizers = build_optimizers(
        model, weight_decay=args.weight_decay, adamw_lr=args.learning_rate,
        muon_lr=args.muon_lr, betas=(args.beta1, args.beta2),
        device_type=device_type, use_muon=args.muon,
    )
    # remember each group's base lr so the schedule can scale it
    base_lrs = [[g["lr"] for g in opt.param_groups] for opt in optimizers]

    if args.compile:
        print("compiling model...")
        model = torch.compile(model)

    def lr_factor(it):
        if it < args.warmup_iters:
            return (it + 1) / (args.warmup_iters + 1)
        if it > args.lr_decay_iters:
            return args.min_lr_frac
        ratio = (it - args.warmup_iters) / (args.lr_decay_iters - args.warmup_iters)
        coeff = 0.5 * (1.0 + math.cos(math.pi * ratio))
        return args.min_lr_frac + coeff * (1 - args.min_lr_frac)

    @torch.no_grad()
    def estimate_loss():
        model.eval()
        out = {}
        for split in ("train", "val"):
            losses = torch.zeros(args.eval_iters)
            for k in range(args.eval_iters):
                X, Y = get_batch(split)
                with ctx:
                    _, loss = model(X, Y)
                losses[k] = loss.item()
            out[split] = losses.mean().item()
        model.train()
        return out

    os.makedirs(args.out_dir, exist_ok=True)
    best_val = float("inf")
    model.train()

    # timing instrumentation
    t0 = time.time()
    started = datetime.datetime.now()
    tokens_per_iter = args.batch_size * args.block_size * args.grad_accum
    print(f"training started {started:%Y-%m-%d %H:%M:%S} on {args.device} | "
          f"{tokens_per_iter:,} tokens/iter | target {args.max_iters} iters", flush=True)

    for it in range(args.max_iters + 1):
        # set learning rate for this step
        factor = lr_factor(it)
        for opt, bases in zip(optimizers, base_lrs):
            for g, base in zip(opt.param_groups, bases):
                g["lr"] = base * factor

        if it % args.eval_interval == 0 or it == args.max_iters:
            losses = estimate_loss()
            el = time.time() - t0
            tps = (it * tokens_per_iter / el) if el > 0 else 0.0
            print(f"[{time.strftime('%H:%M:%S')}] iter {it}: train {losses['train']:.4f} | "
                  f"val {losses['val']:.4f} | lr_factor {factor:.3f} | "
                  f"{el / 60:.1f}m elapsed | {tps:,.0f} tok/s", flush=True)
            if losses["val"] < best_val:
                best_val = losses["val"]
                raw = getattr(model, "_orig_mod", model)  # unwrap torch.compile
                torch.save(
                    {"model": raw.state_dict(), "config": cfg.__dict__,
                     "iter": it, "best_val": best_val, "args": vars(args),
                     "elapsed_sec": round(time.time() - t0, 1), "started": started.isoformat()},
                    os.path.join(args.out_dir, "ckpt.pt"),
                )

        if it == args.max_iters:
            break

        # forward/backward with gradient accumulation
        for micro in range(args.grad_accum):
            X, Y = get_batch("train")
            with ctx:
                _, loss = model(X, Y)
                loss = loss / args.grad_accum
            scaler.scale(loss).backward()

        if args.grad_clip > 0:
            for opt in optimizers:
                scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        for opt in optimizers:
            scaler.step(opt)
        scaler.update()
        for opt in optimizers:
            opt.zero_grad(set_to_none=True)

        if it % args.log_interval == 0:
            print(f"  step {it}: loss {loss.item() * args.grad_accum:.4f}")

    elapsed = time.time() - t0
    ended = datetime.datetime.now()
    total_toks = args.max_iters * tokens_per_iter
    print(f"done. best val loss {best_val:.4f}. checkpoint in {args.out_dir}/ckpt.pt")
    print(f"trained {args.max_iters} iters in {int(elapsed // 60)}m{int(elapsed % 60):02d}s on {args.device} "
          f"({total_toks:,} tokens, {total_toks / elapsed:,.0f} tok/s, {elapsed / args.max_iters:.2f} s/iter)", flush=True)
    print(f"started {started:%Y-%m-%d %H:%M:%S} | ended {ended:%Y-%m-%d %H:%M:%S}", flush=True)


if __name__ == "__main__":
    main()
