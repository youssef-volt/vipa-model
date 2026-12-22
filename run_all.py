#!/usr/bin/env python3
"""VIPA AI - one entry point that runs the whole project top to bottom.

  python run_all.py                      # full run: data -> tokenizer -> train -> samples
  python run_all.py --preset tiny --steps 60 --quick   # tiny CPU proof run

Every stage is skipped if its output already exists, so re-running resumes work
instead of redoing it.
"""
import argparse
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from vipa.data import prepare                    # noqa: E402
from vipa.tokenizer import BPETokenizer          # noqa: E402
from vipa.train import PRESETS, PRESET_TOKENS    # noqa: E402

DATA = os.path.join(ROOT, "data")
PREP = os.path.join(DATA, "prepared")
RAW = os.path.join(DATA, "raw")


def sh(cmd):
    print("\n$ " + " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=ROOT)


def build_data(args):
    train_txt = os.path.join(PREP, "train.txt")
    if os.path.exists(train_txt) and not args.rebuild_data:
        print(f"[data] using existing {train_txt} "
              f"({os.path.getsize(train_txt)/1e6:.1f} MB)")
        return
    limit = ["--limit-bytes", str(args.limit_bytes)] if args.limit_bytes else []
    sh([sys.executable, "data/build_dataset.py", "--source", "arz-wiki",
        "--download"] + limit)
    sh([sys.executable, "data/build_dataset.py", "--source", "tatoeba", "--download"])
    sh([sys.executable, "data/build_dataset.py", "--source", "split"])


def build_tokenizer(args):
    path = os.path.join(PREP, "tokenizer.json")
    vocab = PRESETS[args.preset]["vocab_size"]
    if os.path.exists(path) and not args.rebuild_tokenizer:
        tok = BPETokenizer.load(path)
        if tok.vocab_size == vocab:
            print(f"[tokenizer] using existing {path} (vocab {tok.vocab_size})")
            return tok
        print(f"[tokenizer] existing vocab {tok.vocab_size} != {vocab}, retraining")
    print(f"[tokenizer] training BPE vocab={vocab} on up to {args.tokenizer_mb} MB")
    t0 = time.time()
    text = ""
    with open(os.path.join(PREP, "train.txt"), encoding="utf-8") as f:
        for line in f:
            text += line
            if len(text) >= args.tokenizer_mb * 1_000_000:
                break
    tok = BPETokenizer.train(text, vocab)
    tok.save(path)
    print(f"[tokenizer] saved {path} in {time.time()-t0:.0f}s")
    return tok


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--preset", default="small", choices=list(PRESETS))
    p.add_argument("--steps", type=int, default=0, help="0 = derive from token target")
    p.add_argument("--tokenizer-mb", type=float, default=12.0)
    p.add_argument("--limit-bytes", type=int, default=0,
                   help="only read the first N bytes of the wiki dump (0 = all)")
    p.add_argument("--rebuild-data", action="store_true")
    p.add_argument("--rebuild-tokenizer", action="store_true")
    p.add_argument("--quick", action="store_true", help="tiny CPU proof run")
    p.add_argument("--out-dir", default=os.path.join(ROOT, "runs/vipa"))
    p.add_argument("--micro-batch", type=int, default=0)
    p.add_argument("--grad-accum", type=int, default=0)
    p.add_argument("--force-data", action="store_true",
                   help="rebuild the corpus even if data/prepared/train.txt exists")
    args = p.parse_args(argv)

    if args.quick:
        args.preset = "tiny"
        args.limit_bytes = args.limit_bytes or 6_000_000
        args.tokenizer_mb = 1.0
        args.steps = args.steps or 60

    build_data(args)
    tok = build_tokenizer(args)
    prepare(PREP, tok, PREP)

    cfg = PRESETS[args.preset]
    mb = args.micro_batch or (16 if args.preset != "tiny" else 4)
    ga = args.grad_accum or (1 if args.preset != "tiny" else 1)
    steps = args.steps
    if not steps:
        target = PRESET_TOKENS[args.preset]
        steps = max(100, int(target / (mb * ga * cfg["block_size"])))

    last = os.path.join(args.out_dir, "last.pt")
    resume = ["--resume"] if os.path.exists(last) else []
    if resume:
        print(f"[train] found {last}, resuming (this is how a dropped session continues)")
    sh([sys.executable, "-m", "vipa.train", "--preset", args.preset,
        "--data", PREP, "--out-dir", args.out_dir, "--max-steps", str(steps),
        "--micro-batch", str(mb), "--grad-accum", str(ga),
        "--save-interval", "200", "--eval-interval", "250",
        "--log-interval", "10"] + resume)

    ckpt = os.path.join(args.out_dir, "best.pt")
    if not os.path.exists(ckpt):
        ckpt = os.path.join(args.out_dir, "last.pt")
    sh([sys.executable, "-m", "vipa.sample", "--ckpt", ckpt,
        "--tokenizer", os.path.join(PREP, "tokenizer.json"),
        "--prompt", "النهاردة", "--tokens", "80", "--samples", "2"])


if __name__ == "__main__":
    main()
