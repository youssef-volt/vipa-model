"""Talk to a VIPA checkpoint: render the chat template, sample, stop at the turn end.

    python -m vipa.chat --ckpt runs/sft/best.pt --prompt "ازيك، انت مين؟"

For the before/after comparison that goes in the report:

    python -m vipa.chat --base runs/base/best.pt --ckpt runs/sft/best.pt \
        --prompts-file eval/arz_prompts.txt --out runs/sft/samples_compare.json

The base model has no idea what "المساعد:" means - it was never trained on the
template - so it is given the same prompt text and simply continues it. That is
the honest comparison: same prompt, same decoding, same tokenizer.
"""
import argparse
import json
import os

import torch
import torch.nn.functional as F

from . import chatfmt
from .model import VIPA
from .tokenizer import BPETokenizer


def load(ckpt_path, tokenizer_path, device="cpu"):
    ck = torch.load(ckpt_path, map_location=device)
    model = VIPA(ck["cfg"]).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    tok = BPETokenizer.load(tokenizer_path)
    return model, tok, ck


@torch.no_grad()
def answer(model, tok, prompt, max_new_tokens=120, temperature=0.8, top_k=40,
           top_p=0.95, device="cpu", seed=None, rep_penalty=1.0):
    """Sample an answer to one prompt and stop when the next user turn starts."""
    if seed is not None:
        torch.manual_seed(seed)
    ids = tok.encode(chatfmt.prompt_text(prompt))
    idx = torch.tensor([ids], dtype=torch.long, device=device)
    out = []
    for _ in range(max_new_tokens):
        ctx = idx[:, -model.cfg["block_size"]:]
        logits, _ = model(ctx)
        logits = logits[:, -1, :].float() / max(temperature, 1e-6)
        if rep_penalty and rep_penalty != 1.0 and out:
            # a 17M model falls into "أتمنى أجاوبك على السؤال ده" loops without
            # this; it is a sampling fix, not a change to the model
            seen = torch.tensor(sorted(set(out)), dtype=torch.long, device=logits.device)
            vals = logits[:, seen]
            logits[:, seen] = torch.where(vals > 0, vals / rep_penalty, vals * rep_penalty)
        if top_k:
            v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits[logits < v[:, [-1]]] = -float("inf")
        if top_p and top_p < 1.0:
            s, order = torch.sort(logits, descending=True, dim=-1)
            probs = F.softmax(s, dim=-1).cumsum(-1)
            drop = probs - probs[..., 0:1] > top_p
            drop[..., 0] = False
            s[drop] = -float("inf")
            logits = torch.full_like(logits, -float("inf")).scatter(1, order, s)
        nxt = torch.multinomial(F.softmax(logits, dim=-1), 1)
        idx = torch.cat((idx, nxt), dim=1)
        out.append(nxt.item())
        if chatfmt.STOP in tok.decode(out):
            break
    return chatfmt.strip_answer(tok.decode(out))


def read_prompts(path):
    with open(path, encoding="utf-8") as f:
        return [ln.strip() for ln in f if ln.strip() and not ln.startswith("#")]


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="runs/sft/best.pt")
    p.add_argument("--base", default="", help="second checkpoint for a side-by-side run")
    p.add_argument("--tokenizer", default="data/base/tokenizer.json")
    p.add_argument("--prompt", action="append", default=[])
    p.add_argument("--prompts-file", default="")
    p.add_argument("--tokens", type=int, default=120)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-k", type=int, default=40)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--samples", type=int, default=1)
    p.add_argument("--rep-penalty", type=float, default=1.15,
                   help="repeat penalty over tokens already generated (1.0 = off)")
    p.add_argument("--device", default="cpu")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--out", default="")
    args = p.parse_args(argv)

    prompts = list(args.prompt)
    if args.prompts_file:
        prompts += read_prompts(args.prompts_file)
    if not prompts:
        raise SystemExit("no prompts: pass --prompt or --prompts-file")

    tuned, tok, ck = load(args.ckpt, args.tokenizer, args.device)
    base = None
    if args.base:
        base, _, bck = load(args.base, args.tokenizer, args.device)

    print(f"# ckpt={args.ckpt} step={ck.get('step')} "
          f"val={ck.get('best_val')} params={tuned.num_params()/1e6:.2f}M")
    rows = []
    for prompt in prompts:
        row = {"prompt": prompt}
        if base is not None:
            row["base"] = [answer(base, tok, prompt, args.tokens, args.temperature,
                                  args.top_k, args.top_p, args.device, args.seed + i,
                                  args.rep_penalty)
                           for i in range(args.samples)]
        row["tuned"] = [answer(tuned, tok, prompt, args.tokens, args.temperature,
                               args.top_k, args.top_p, args.device, args.seed + i,
                               args.rep_penalty)
                        for i in range(args.samples)]
        rows.append(row)
        if any(not a.strip() for a in row["tuned"]):
            print("WARNING: empty answer - the model is copying its input; check "
                  "the label shift in vipa/sft.py")
        print(f"\n--- {prompt}")
        for i in range(args.samples):
            if base is not None:
                print(f"  [base ] {row['base'][i]}")
            print(f"  [tuned] {row['tuned'][i]}")

    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump({"ckpt": args.ckpt, "base": args.base or None,
                       "decoding": dict(temperature=args.temperature, top_k=args.top_k,
                                        top_p=args.top_p, tokens=args.tokens,
                                        seed=args.seed, rep_penalty=args.rep_penalty),
                       "rows": rows}, f, indent=2, ensure_ascii=False)
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
