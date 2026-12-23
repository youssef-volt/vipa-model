#!/usr/bin/env python3
"""VIPA AI - one command for the whole instruction-tuning stage.

  python run_sft.py --base runs/base/best.pt --base-tokenizer data/base/tokenizer.json

What it does, in order, skipping any stage whose output already exists:

  1. a slice of the Egyptian corpus (plain text), for the LM mix and for a
     forgetting check - the same builder as the base run, just fewer bytes
  2. tokenize it with the base run's tokenizer (never retrained)
  3. build the instruction data (Aya, human-written, see data/sft-sources.md)
  4. score the base checkpoint on both val sets (the "before" numbers)
  5. instruction-tune from that checkpoint
  6. run the fixed Egyptian prompts on both checkpoints, side by side
"""
import argparse
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from vipa.data import prepare                        # noqa: E402
from vipa.tokenizer import BPETokenizer              # noqa: E402

PREP = os.path.join(ROOT, "data/prepared")
SFT = os.path.join(ROOT, "data/sft")


def sh(cmd):
    print("\n$ " + " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=ROOT)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--base", default="runs/base/best.pt")
    p.add_argument("--base-tokenizer", default="data/base/tokenizer.json")
    p.add_argument("--limit-bytes", type=int, default=200_000_000,
                   help="how much of the Egyptian Wikipedia dump to read")
    p.add_argument("--out-dir", default="runs/sft")
    p.add_argument("--max-steps", type=int, default=600)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--lm-mix", type=float, default=0.5)
    p.add_argument("--micro-batch", type=int, default=16)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--rebuild-data", action="store_true")
    p.add_argument("--skip-data", action="store_true")
    p.add_argument("--skip-train", action="store_true")
    args = p.parse_args(argv)

    tok_path = args.base_tokenizer
    if not os.path.exists(tok_path):
        sys.exit(f"no tokenizer at {tok_path} - it must be the base run's tokenizer")

    if not args.skip_data:
        if args.rebuild_data or not os.path.exists(os.path.join(PREP, "train.bin")):
            sh([sys.executable, "data/build_dataset.py", "--source", "arz-wiki",
                "--download", "--limit-bytes", str(args.limit_bytes)])
            sh([sys.executable, "data/build_dataset.py", "--source", "tatoeba",
                "--download"])
            sh([sys.executable, "data/build_dataset.py", "--source", "split"])
            tok = BPETokenizer.load(tok_path)
            prepare(PREP, tok, PREP, force=args.rebuild_data)
        else:
            print(f"[data] using existing {PREP}/train.bin")
        sh([sys.executable, "data/build_sft.py", "--tokenizer", tok_path,
            "--out-dir", SFT] + (["--force"] if args.rebuild_data else []))

    sh([sys.executable, "-m", "vipa.sft", "--init", args.base, "--sft-data", SFT,
        "--lm-data", PREP, "--out-dir", args.out_dir, "--eval-only"])

    if not args.skip_train:
        last = os.path.join(args.out_dir, "last.pt")
        resume = ["--resume"] if os.path.exists(last) else []
        sh([sys.executable, "-m", "vipa.sft", "--init", args.base, "--sft-data", SFT,
            "--lm-data", PREP, "--out-dir", args.out_dir,
            "--max-steps", str(args.max_steps), "--lr", str(args.lr),
            "--lm-mix", str(args.lm_mix), "--micro-batch", str(args.micro_batch),
            "--grad-accum", str(args.grad_accum),
            "--save-interval", "100", "--eval-interval", "40"] + resume)

    best = os.path.join(args.out_dir, "best.pt")
    if not os.path.exists(best):
        best = os.path.join(args.out_dir, "last.pt")
    out = os.path.join(args.out_dir, "samples_compare.json")
    sh([sys.executable, "-m", "vipa.chat", "--base", args.base, "--ckpt", best,
        "--tokenizer", tok_path, "--prompts-file", "eval/arz_prompts.txt",
        "--tokens", "120", "--out", out])

    with open(out, encoding="utf-8") as f:
        rows = json.load(f)["rows"]
    empty = sum(1 for r in rows if any(not a.strip() for a in r["tuned"]))
    if empty:
        raise SystemExit(f"{empty}/{len(rows)} answers came back empty - the model is "
                         f"copying its input, so the label shift is wrong")
    print(f"samples ok: {len(rows)} prompts, none empty")


if __name__ == "__main__":
    main()
