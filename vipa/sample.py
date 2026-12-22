"""VIPA AI sampling: load a checkpoint and generate Egyptian Arabic text."""
import argparse
import os

import torch

from .model import VIPA
from .tokenizer import BPETokenizer


def load(ckpt_path, tokenizer_path, device="cpu"):
    ck = torch.load(ckpt_path, map_location=device)
    model = VIPA(ck["cfg"]).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    tok = BPETokenizer.load(tokenizer_path)
    return model, tok, ck


def generate(model, tok, prompt="", max_new_tokens=120, temperature=0.9, top_k=50,
             top_p=None, device="cpu", seed=None):
    if seed is not None:
        torch.manual_seed(seed)
    ids = tok.encode(prompt) if prompt else [10]     # 10 = "\n"
    idx = torch.tensor([ids], dtype=torch.long, device=device)
    out = model.generate(idx, max_new_tokens, temperature=temperature, top_k=top_k,
                         top_p=top_p)
    return tok.decode(out[0].tolist())


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="runs/vipa/best.pt")
    p.add_argument("--tokenizer", default="data/prepared/tokenizer.json")
    p.add_argument("--prompt", default="")
    p.add_argument("--tokens", type=int, default=120)
    p.add_argument("--temperature", type=float, default=0.9)
    p.add_argument("--top-k", type=int, default=50)
    p.add_argument("--top-p", type=float, default=0.0)
    p.add_argument("--device", default="cpu")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--samples", type=int, default=3)
    args = p.parse_args(argv)

    if not os.path.exists(args.ckpt):
        raise SystemExit(f"no checkpoint at {args.ckpt}")
    model, tok, ck = load(args.ckpt, args.tokenizer, args.device)
    bv = ck.get("best_val")
    print(f"# ckpt step={ck.get('step')} "
          f"val_loss={'n/a' if bv is None else f'{bv:.3f}'} "
          f"params={model.num_params()/1e6:.2f}M vocab={tok.vocab_size}")
    for i in range(args.samples):
        text = generate(model, tok, args.prompt, args.tokens, args.temperature,
                        args.top_k, args.top_p or None, args.device,
                        seed=None if args.seed is None else args.seed + i)
        print(f"--- sample {i+1} ---")
        print(text)


if __name__ == "__main__":
    main()
