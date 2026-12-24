"""VIPA AI training loop.

One script, one command. Works on a Colab T4 and, at tiny scale, on a CPU.

  python -m vipa.train --preset small --data data/prepared --tokenizer data/prepared/tokenizer.json
"""
import argparse
import json
import math
import os
import time

import torch

from .data import BinDataset
from .model import VIPA

PRESETS = {
    # name            layers heads  dim  block  vocab   ~params  ~tokens
    "tiny":   dict(n_layer=4, n_head=4, n_embd=128, block_size=256,  vocab_size=4096),
    "small":  dict(n_layer=6, n_head=6, n_embd=384, block_size=512,  vocab_size=16384),
    "medium": dict(n_layer=8, n_head=8, n_embd=512, block_size=1024, vocab_size=16384),
    "large":  dict(n_layer=10, n_head=10, n_embd=640, block_size=1024, vocab_size=16384),
    "xl":     dict(n_layer=18, n_head=12, n_embd=768, block_size=1024, vocab_size=16384),
}
PRESET_TOKENS = {"tiny": 2_000_000, "small": 320_000_000, "medium": 700_000_000,
                 "large": 1_200_000_000, "xl": 1_400_000_000}


def lr_at(step, args):
    if step < args.warmup:
        return args.lr * (step + 1) / max(1, args.warmup)
    if step > args.max_steps:
        return args.lr * 0.1
    ratio = (step - args.warmup) / max(1, args.max_steps - args.warmup)
    floor = args.min_lr_frac
    return args.lr * (floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * ratio)))


def get_device(requested="auto"):
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def pick_amp(device, requested="auto"):
    if device != "cuda" or requested == "off":
        return "off", None
    if requested == "auto":
        # is_bf16_supported() reports True on Turing (T4, sm_75), which has no
        # bf16 tensor cores and emulates every matmul: 16.8k tokens/s there
        # against 70k on fp16 for the same model and batch.
        requested = "bf16" if torch.cuda.get_device_capability()[0] >= 8 else "fp16"
    if requested == "bf16":
        return "bf16", None
    return "fp16", torch.amp.GradScaler("cuda")


@torch.no_grad()
def evaluate(model, dataset, args, amp, device, iters=20):
    model.eval()
    losses = torch.zeros(iters)
    for i in range(iters):
        x, y = dataset.get_batch(args.micro_batch)
        x, y = x.to(device), y.to(device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16 if amp == "bf16"
                            else torch.float16, enabled=amp != "off" and device == "cuda"):
            _, loss = model(x, y)
        losses[i] = loss.item()
    model.train()
    return losses.mean().item()


def train(args):
    torch.manual_seed(args.seed)
    device = get_device(args.device)
    amp, scaler = pick_amp(device, args.amp)
    os.makedirs(args.out_dir, exist_ok=True)

    cfg = dict(PRESETS[args.preset])
    if args.vocab_size:
        cfg["vocab_size"] = args.vocab_size
    if args.block_size:
        cfg["block_size"] = args.block_size

    model = VIPA(cfg).to(device)
    n_params = model.num_params()
    train_ds = BinDataset(args.data, "train", cfg["block_size"], device=device)
    val_ds = BinDataset(args.data, "val", cfg["block_size"], device=device)

    decay = [p for n, p in model.named_parameters() if p.dim() >= 2]
    no_decay = [p for n, p in model.named_parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": args.weight_decay},
                             {"params": no_decay, "weight_decay": 0.0}],
                            lr=args.lr, betas=(0.9, 0.95), eps=1e-8, fused=(device == "cuda"))

    start_step = 0
    best_val = float("inf")
    ckpt_path = os.path.join(args.out_dir, "last.pt")
    if args.resume and os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        start_step = ck["step"]
        best_val = ck.get("best_val", float("inf"))
        print(f"resumed from {ckpt_path} at step {start_step}", flush=True)

    print(f"VIPA preset={args.preset} params={n_params/1e6:.2f}M "
          f"(non-embedding {model.num_params(True)/1e6:.2f}M) device={device} amp={amp} "
          f"train_tokens={len(train_ds.data)/1e6:.1f}M", flush=True)

    log_path = os.path.join(args.out_dir, "train_log.jsonl")
    log = open(log_path, "a", encoding="utf-8")
    t_start = time.time()
    model.train()
    t0 = time.time()
    steps_logged = start_step
    tokens_per_step = args.micro_batch * args.grad_accum * cfg["block_size"]
    tok_seen = start_step * tokens_per_step

    for step in range(start_step, args.max_steps):
        lr = lr_at(step, args)
        for g in opt.param_groups:
            g["lr"] = lr
        opt.zero_grad(set_to_none=True)
        total = 0.0
        for _ in range(args.grad_accum):
            x, y = train_ds.get_batch(args.micro_batch)
            x, y = x.to(device), y.to(device)
            ctx = torch.autocast(device_type="cuda",
                                 dtype=torch.bfloat16 if amp == "bf16" else torch.float16,
                                 enabled=amp != "off" and device == "cuda")
            with ctx:
                _, loss = model(x, y)
                loss = loss / args.grad_accum
            (scaler.scale(loss) if scaler else loss).backward()
            total += loss.item()
        if scaler:
            scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        if scaler:
            scaler.step(opt)
            scaler.update()
        else:
            opt.step()
        tok_seen += tokens_per_step

        if step % args.log_interval == 0 or step == args.max_steps - 1:
            dt = time.time() - t0
            rec = dict(step=step, loss=round(total, 4), lr=round(lr, 6),
                       tokens_seen=tok_seen,
                       tok_per_s=round((step + 1 - steps_logged) * tokens_per_step
                                       / max(dt, 1e-9)),
                       elapsed_s=round(time.time() - t_start, 1))
            print(json.dumps(rec), flush=True)
            log.write(json.dumps(rec) + "\n")
            log.flush()
            t0, steps_logged = time.time(), step + 1

        if args.eval_interval and (step + 1) % args.eval_interval == 0:
            val = evaluate(model, val_ds, args, amp, device)
            rec = dict(step=step, val_loss=round(val, 4))
            print("EVAL " + json.dumps(rec), flush=True)
            log.write(json.dumps(rec) + "\n")
            log.flush()
            if val < best_val:
                best_val = val
                torch.save({"model": model.state_dict(), "cfg": cfg, "step": step + 1,
                            "best_val": best_val, "preset": args.preset},
                           os.path.join(args.out_dir, "best.pt"))
        if args.save_interval and (step + 1) % args.save_interval == 0:
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                        "cfg": cfg, "step": step + 1, "best_val": best_val,
                        "preset": args.preset}, ckpt_path)

    torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "cfg": cfg,
                "step": args.max_steps, "best_val": best_val, "preset": args.preset},
               ckpt_path)
    best_path = os.path.join(args.out_dir, "best.pt")
    if not os.path.exists(best_path):
        # short runs never reach an eval interval; always leave a sampleable checkpoint
        torch.save({"model": model.state_dict(), "cfg": cfg, "step": args.max_steps,
                    "best_val": best_val if math.isfinite(best_val) else None,
                    "preset": args.preset}, best_path)
    summary = dict(preset=args.preset, params=n_params,
                   non_embedding_params=model.num_params(True),
                   steps=args.max_steps, tokens_seen=tok_seen,
                   train_tokens=int(len(train_ds.data)),
                   val_loss=best_val if math.isfinite(best_val) else None,
                   device=device, amp=amp)
    with open(os.path.join(args.out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("done: " + json.dumps(summary), flush=True)
    log.close()
    return summary


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--preset", default="small", choices=list(PRESETS))
    p.add_argument("--data", default="data/prepared", help="dir with train.bin/val.bin")
    p.add_argument("--out-dir", default="runs/vipa")
    p.add_argument("--max-steps", type=int, default=5000)
    p.add_argument("--micro-batch", type=int, default=8)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--min-lr-frac", type=float, default=0.1)
    p.add_argument("--warmup", type=int, default=100)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--log-interval", type=int, default=10)
    p.add_argument("--eval-interval", type=int, default=250)
    p.add_argument("--save-interval", type=int, default=500)
    p.add_argument("--vocab-size", type=int, default=0)
    p.add_argument("--block-size", type=int, default=0)
    p.add_argument("--device", default="auto")
    p.add_argument("--amp", default="auto", choices=["auto", "bf16", "fp16", "off"])
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--resume", action="store_true")
    return p.parse_args(argv)


if __name__ == "__main__":
    train(parse_args())
