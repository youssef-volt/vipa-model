"""VIPA AI instruction tuning (SFT) on top of the pretrained checkpoint.

Same model, same tokenizer, same fp16 path as `vipa.train`; what changes is the
objective. The pretrained checkpoint learned to continue Egyptian text. Here it
learns to answer: every example is

    المستخدم: <prompt>\nالمساعد: <answer>\n

and the loss is computed on the answer tokens only (`ignore_index=-1` masks the
prompt and the tags). Nothing else about the model moves.

A fraction of the batches (`--lm-mix`) are plain text from the Egyptian corpus
with the original full-token loss. That keeps the Egyptian voice and stops a
few thousand instruction pairs from overwriting the language the base run
learned. The mix is reported separately in the log as `lm_loss` vs `sft_loss`.

  python -m vipa.sft --init runs/base/best.pt --tokenizer data/base/tokenizer.json \
      --sft-data data/sft --lm-data data/prepared --out-dir runs/sft
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch

from .data import BinDataset
from .model import VIPA
from .train import get_device, lr_at, pick_amp


class SFTWindows:
    """Fixed windows of (token ids, labels) built by data/build_sft.py.

    The label file is aligned to its own window: lbl[i] is the score for the
    token AT i. The model predicts the next token, so the batch labels are
    lbl[o+1 : o+T+1] - the same one-token shift the base trainer uses in
    vipa/data.py (y = data[i+1:i+1+T]).

    This shift is the whole ballgame: without it the model is asked to predict
    the token it was just handed, which it learns perfectly (loss 0.015) and
    which produces a model that copies its input - at sampling time, an endless
    run of the last prompt token.
    """

    def __init__(self, data_dir, split, block_size, device="cpu"):
        tok_path = os.path.join(data_dir, f"{split}.tok")
        lbl_path = os.path.join(data_dir, f"{split}.lbl")
        self.tok = np.memmap(tok_path, dtype=np.uint16, mode="r")
        self.lbl = np.memmap(lbl_path, dtype=np.int32, mode="r")
        if len(self.tok) != len(self.lbl):
            raise ValueError(f"{tok_path} and {lbl_path} differ in length")
        if len(self.tok) % block_size:
            raise ValueError(f"{split}: {len(self.tok)} tokens is not a multiple of "
                             f"block_size {block_size}")
        self.block_size = block_size
        self.n = len(self.tok) // block_size
        self.device = device
        self.path = tok_path

    def __len__(self):
        return self.n

    def _labels(self, offset):
        """Targets for the window starting at `offset`: the next-token labels."""
        start = offset + 1
        end = start + self.block_size
        if end <= len(self.lbl):
            return np.asarray(self.lbl[start:end], dtype=np.int64)
        y = np.full(self.block_size, -1, dtype=np.int64)
        have = max(0, len(self.lbl) - start)
        if have:
            y[:have] = np.asarray(self.lbl[start:], dtype=np.int64)
        return y

    def get_batch(self, batch_size, generator=None):
        ix = torch.randint(self.n, (batch_size,), generator=generator)
        xs, ys = [], []
        for i in ix.tolist():
            o = i * self.block_size
            xs.append(torch.from_numpy(
                np.asarray(self.tok[o:o + self.block_size], dtype=np.int64)))
            ys.append(torch.from_numpy(self._labels(o)))
        x, y = torch.stack(xs), torch.stack(ys)
        if self.device.startswith("cuda"):
            x = x.pin_memory().to(self.device, non_blocking=True)
            y = y.pin_memory().to(self.device, non_blocking=True)
        return x, y


def load_model(init, cfg_override=None, device="cpu"):
    if init in ("none", "", None):
        from .train import PRESETS
        cfg = dict(PRESETS[(cfg_override or {}).get("preset", "tiny")])
        return VIPA(cfg).to(device), cfg, dict(step=0, best_val=None)
    ck = torch.load(init, map_location=device)
    model = VIPA(ck["cfg"]).to(device)
    model.load_state_dict(ck["model"])
    return model, ck["cfg"], ck


@torch.no_grad()
def evaluate(model, dataset, args, amp, device, iters=20, seed=12345):
    """Val loss with a fixed generator, so every model is scored on the same batches."""
    model.eval()
    gen = torch.Generator().manual_seed(seed)
    total, valid = 0.0, 0
    for _ in range(iters):
        x, y = dataset.get_batch(args.micro_batch, generator=gen)
        x, y = x.to(device), y.to(device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16 if amp == "bf16"
                            else torch.float16, enabled=amp != "off" and device == "cuda"):
            _, loss = model(x, y)
        if torch.isfinite(loss):
            total += loss.item()
            valid += 1
    model.train()
    return total / max(valid, 1)


def train(args):
    torch.manual_seed(args.seed)
    device = get_device(args.device)
    amp, scaler = pick_amp(device, args.amp)
    os.makedirs(args.out_dir, exist_ok=True)

    model, cfg, ck = load_model(args.init, {"preset": args.preset}, device)
    block = cfg["block_size"]
    sft_train = SFTWindows(args.sft_data, "train", block, device)
    sft_val = SFTWindows(args.sft_data, "val", block, device)
    lm_train = lm_val = None
    if args.lm_data and args.lm_mix > 0:
        lm_train = BinDataset(args.lm_data, "train", block, device=device)
        lm_val = BinDataset(args.lm_data, "val", block, device=device)

    print(f"VIPA-SFT init={args.init} step={ck.get('step')} "
          f"params={model.num_params()/1e6:.2f}M device={device} amp={amp} "
          f"sft_windows={len(sft_train)} val_windows={len(sft_val)} "
          f"lm_mix={args.lm_mix}", flush=True)

    if args.eval_only:
        out = dict(init=args.init, sft_val_loss=round(
            evaluate(model, sft_val, args, amp, device, args.eval_iters), 4))
        if lm_val is not None:
            out["lm_val_loss"] = round(
                evaluate(model, lm_val, args, amp, device, args.eval_iters), 4)
        print("EVAL-ONLY " + json.dumps(out), flush=True)
        return out

    # A quick alignment check before spending GPU time: the model must be asked
    # for the token AFTER each input position. If the shift is wrong the loss
    # collapses to near zero and the model only learns to copy its input.
    xb, yb = sft_train.get_batch(4, generator=torch.Generator().manual_seed(0))
    if not (yb >= 0).any():
        raise SystemExit("the batch has no scored targets - the label shift is wrong")
    print(f"label check: window[0] last input token {int(xb[0, -1])}, "
          f"first scored target {int(yb[0][(yb[0] >= 0)][0])}", flush=True)

    decay = [p for n, p in model.named_parameters() if p.dim() >= 2]
    no_decay = [p for n, p in model.named_parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": args.weight_decay},
                             {"params": no_decay, "weight_decay": 0.0}],
                            lr=args.lr, betas=(0.9, 0.95), eps=1e-8,
                            fused=(device == "cuda"))

    start_step = 0
    best_val = float("inf")
    ckpt_path = os.path.join(args.out_dir, "last.pt")
    if args.resume and os.path.exists(ckpt_path):
        rk = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(rk["model"])
        opt.load_state_dict(rk["opt"])
        start_step = rk["step"]
        best_val = rk.get("best_val", float("inf"))
        print(f"resumed from {ckpt_path} at step {start_step}", flush=True)

    log_path = os.path.join(args.out_dir, "train_log.jsonl")
    log = open(log_path, "a", encoding="utf-8")
    t_start = time.time()
    model.train()
    t0 = time.time()
    steps_logged = start_step
    tokens_per_step = args.micro_batch * args.grad_accum * block
    tok_seen = start_step * tokens_per_step
    rng = np.random.default_rng(args.seed + start_step)
    window_gen = torch.Generator().manual_seed(args.seed)

    for step in range(start_step, args.max_steps):
        lr = lr_at(step, args)
        for g in opt.param_groups:
            g["lr"] = lr
        opt.zero_grad(set_to_none=True)
        is_lm = lm_train is not None and rng.random() < args.lm_mix
        dataset = lm_train if is_lm else sft_train
        total = 0.0
        for _ in range(args.grad_accum):
            x, y = dataset.get_batch(args.micro_batch, generator=window_gen)
            x, y = x.to(device), y.to(device)
            with torch.autocast(device_type="cuda",
                                dtype=torch.bfloat16 if amp == "bf16" else torch.float16,
                                enabled=amp != "off" and device == "cuda"):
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
                       kind="lm" if is_lm else "sft", tokens_seen=tok_seen,
                       tok_per_s=round((step + 1 - steps_logged) * tokens_per_step
                                       / max(dt, 1e-9)),
                       elapsed_s=round(time.time() - t_start, 1))
            print(json.dumps(rec), flush=True)
            log.write(json.dumps(rec) + "\n")
            log.flush()
            t0, steps_logged = time.time(), step + 1

        if args.eval_interval and (step + 1) % args.eval_interval == 0:
            val = evaluate(model, sft_val, args, amp, device, args.eval_iters)
            rec = dict(step=step, sft_val_loss=round(val, 4))
            if lm_val is not None:
                rec["lm_val_loss"] = round(
                    evaluate(model, lm_val, args, amp, device, args.eval_iters), 4)
            print("EVAL " + json.dumps(rec), flush=True)
            log.write(json.dumps(rec) + "\n")
            log.flush()
            if val < best_val:
                best_val = val
                torch.save({"model": model.state_dict(), "cfg": cfg, "step": step + 1,
                            "best_val": best_val, "preset": args.preset,
                            "init": args.init, "sft": True}, os.path.join(args.out_dir,
                                                                         "best.pt"))
        if args.save_interval and (step + 1) % args.save_interval == 0:
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                        "cfg": cfg, "step": step + 1, "best_val": best_val,
                        "preset": args.preset, "init": args.init, "sft": True},
                       ckpt_path)

    torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "cfg": cfg,
                "step": args.max_steps, "best_val": best_val, "preset": args.preset,
                "init": args.init, "sft": True}, ckpt_path)
    best_path = os.path.join(args.out_dir, "best.pt")
    if not os.path.exists(best_path):
        torch.save({"model": model.state_dict(), "cfg": cfg, "step": args.max_steps,
                    "best_val": best_val if math.isfinite(best_val) else None,
                    "preset": args.preset, "init": args.init, "sft": True}, best_path)
    summary = dict(init=args.init, params=model.num_params(),
                   steps=args.max_steps, tokens_seen=tok_seen,
                   sft_val_loss=best_val if math.isfinite(best_val) else None,
                   lr=args.lr, lm_mix=args.lm_mix, micro_batch=args.micro_batch,
                   grad_accum=args.grad_accum, block_size=block,
                   device=device, amp=amp, seed=args.seed)
    with open(os.path.join(args.out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("done: " + json.dumps(summary), flush=True)
    log.close()
    return summary


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--init", default="runs/base/best.pt",
                   help="base checkpoint, or 'none' for a random model (smoke test)")
    p.add_argument("--preset", default="small", help="only used when --init none")
    p.add_argument("--tokenizer", default="data/base/tokenizer.json")
    p.add_argument("--sft-data", default="data/sft")
    p.add_argument("--lm-data", default="data/prepared")
    p.add_argument("--lm-mix", type=float, default=0.5,
                   help="fraction of steps that use plain Egyptian text instead of SFT")
    p.add_argument("--out-dir", default="runs/sft")
    p.add_argument("--max-steps", type=int, default=600)
    p.add_argument("--micro-batch", type=int, default=16)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--min-lr-frac", type=float, default=0.1)
    p.add_argument("--warmup", type=int, default=40)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--log-interval", type=int, default=10)
    p.add_argument("--eval-interval", type=int, default=40)
    p.add_argument("--eval-iters", type=int, default=12)
    p.add_argument("--save-interval", type=int, default=100)
    p.add_argument("--device", default="auto")
    p.add_argument("--amp", default="auto", choices=["auto", "bf16", "fp16", "off"])
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--eval-only", action="store_true",
                   help="score the checkpoint on the SFT and LM val sets and exit")
    return p.parse_args(argv)


if __name__ == "__main__":
    train(parse_args())
