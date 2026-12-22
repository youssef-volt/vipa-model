#!/usr/bin/env python3
"""VIPA AI smoke test - proves the whole pipeline runs end to end.

It builds a small real corpus from the prepared Egyptian-Arabic text, trains our
own BPE tokenizer, tokenizes it, trains the tiny preset for a few dozen steps on
CPU, evaluates, samples, and writes runs/smoke/smoke_report.json with measured
numbers. This is a pipeline proof, not a trained model.

  python smoke_test.py --steps 60 --corpus-mb 12
"""
import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

import torch  # noqa: E402

from vipa.data import prepare  # noqa: E402
from vipa.model import VIPA  # noqa: E402
from vipa.sample import generate  # noqa: E402
from vipa.tokenizer import BPETokenizer  # noqa: E402
from vipa.train import PRESETS, parse_args, train  # noqa: E402


def make_corpus(src_files, out_dir, corpus_mb, val_mb=0.4):
    os.makedirs(out_dir, exist_ok=True)
    text = ""
    for src in src_files:
        with open(src, encoding="utf-8") as f:
            text += f.read(int(corpus_mb * 1_000_000 * 2))
        if len(text) >= (corpus_mb + val_mb) * 1_000_000:
            break
    text = text[:int((corpus_mb + val_mb) * 1_000_000)]
    cut = int(len(text) * val_mb / (corpus_mb + val_mb))
    val, tr = text[:cut], text[cut:]
    for name, body in (("val.txt", val), ("train.txt", tr)):
        with open(os.path.join(out_dir, name), "w", encoding="utf-8") as f:
            f.write(body)
    return len(text)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=60)
    p.add_argument("--corpus-mb", type=float, default=12.0)
    p.add_argument("--tokenizer-mb", type=float, default=1.5)
    p.add_argument("--work", default=os.path.join(ROOT, "runs/smoke"))
    p.add_argument("--reuse", action="store_true", help="keep an existing run, only report")
    p.add_argument("--data-src", default=os.path.join(ROOT, "data/prepared/arz-wiki.txt"))
    args = p.parse_args(argv)

    os.makedirs(args.work, exist_ok=True)
    corpus_dir = os.path.join(args.work, "corpus")
    report = {"machine": {"cores": os.cpu_count(),
                          "ram_gb": round(os.sysconf("SC_PAGE_SIZE") *
                                          os.sysconf("SC_PHYS_PAGES") / 1e9, 1),
                          "torch": torch.__version__,
                          "cuda": torch.cuda.is_available()},
              "steps": []}

    t = time.time()
    if not os.path.exists(os.path.join(corpus_dir, "train.txt")):
        chars = make_corpus([args.data_src], corpus_dir, args.corpus_mb)
    else:
        chars = sum(len(open(os.path.join(corpus_dir, f), encoding="utf-8").read())
                    for f in ("train.txt", "val.txt"))
    report["corpus"] = {"chars": chars, "source": args.data_src,
                        "build_s": round(time.time() - t, 1)}
    print(f"[1/5] corpus: {chars/1e6:.1f}M chars from {args.data_src}", flush=True)

    t = time.time()
    tok_path = os.path.join(args.work, "tokenizer.json")
    if os.path.exists(tok_path):
        tok = BPETokenizer.load(tok_path)
    else:
        with open(os.path.join(corpus_dir, "train.txt"), encoding="utf-8") as f:
            sample = f.read(int(args.tokenizer_mb * 1_000_000))
        tok = BPETokenizer.train(sample, PRESETS["tiny"]["vocab_size"])
        tok.save(tok_path)
    report["tokenizer"] = {"vocab_size": tok.vocab_size,
                           "train_chars": int(args.tokenizer_mb * 1_000_000),
                           "train_s": round(time.time() - t, 1)}
    print(f"[2/5] tokenizer: vocab {tok.vocab_size} in {report['tokenizer']['train_s']}s",
          flush=True)

    t = time.time()
    prepare(corpus_dir, tok, corpus_dir, force=True)
    n_train = os.path.getsize(os.path.join(corpus_dir, "train.bin")) // 2
    n_val = os.path.getsize(os.path.join(corpus_dir, "val.bin")) // 2
    report["dataset"] = {"train_tokens": n_train, "val_tokens": n_val,
                         "chars_per_token": round(chars / (n_train + n_val), 2),
                         "tokenize_s": round(time.time() - t, 1)}
    print(f"[3/5] dataset: {n_train:,} train tokens, {n_val:,} val tokens, "
          f"{report['dataset']['chars_per_token']} chars/token in "
          f"{report['dataset']['tokenize_s']}s", flush=True)

    out_dir = os.path.join(args.work, "run")
    train_args = parse_args(["--preset", "tiny", "--data", corpus_dir,
                             "--out-dir", out_dir, "--max-steps", str(args.steps),
                             "--micro-batch", "4", "--grad-accum", "1",
                             "--log-interval", "5", "--eval-interval", "20",
                             "--save-interval", "20", "--warmup", "10", "--lr", "1e-3"])
    t = time.time()
    if args.reuse and os.path.exists(os.path.join(out_dir, "best.pt")):
        summary = json.load(open(os.path.join(out_dir, "summary.json"), encoding="utf-8")) \
            if os.path.exists(os.path.join(out_dir, "summary.json")) else {"steps": args.steps}
        print("[4/5] reusing existing run", flush=True)
    else:
        summary = train(train_args)
    report["train"] = {**summary, "wall_s": round(time.time() - t, 1)}
    print(f"[4/5] trained tiny {summary['steps']} steps in {report['train']['wall_s']}s",
          flush=True)

    t = time.time()
    ckpt = os.path.join(out_dir, "best.pt")
    if not os.path.exists(ckpt):
        ckpt = os.path.join(out_dir, "last.pt")
    ck = torch.load(ckpt, map_location="cpu")
    model = VIPA(ck["cfg"])
    model.load_state_dict(ck["model"])
    model.eval()
    samples = []
    for prompt in ("النهاردة", "أنا طالب", ""):
        samples.append({"prompt": prompt,
                        "text": generate(model, tok, prompt, 60, 0.9, 40, None, "cpu",
                                         seed=1234)[:400]})
    report["samples"] = samples
    report["sample_s"] = round(time.time() - t, 1)
    print(f"[5/5] sampled in {report['sample_s']}s", flush=True)

    log_path = os.path.join(out_dir, "train_log.jsonl")
    if os.path.exists(log_path):
        rows = [json.loads(l) for l in open(log_path, encoding="utf-8") if l.strip()]
        losses = [r for r in rows if "loss" in r]
        report["loss_curve"] = losses[:: max(1, len(losses) // 15)] + [losses[-1]]
        report["evals"] = [r for r in rows if "val_loss" in r]
    with open(os.path.join(args.work, "smoke_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(json.dumps(report, indent=2, ensure_ascii=False)[:4000], flush=True)


if __name__ == "__main__":
    main()
