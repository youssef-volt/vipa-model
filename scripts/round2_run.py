#!/usr/bin/env python3
"""VIPA AI round two: the whole multi-session run in one script.

The run is bigger than one free Colab session, so every stage is resumable and
every checkpoint goes to the private release `round2` in `vipa-checkpoints`.
A new session re-runs the same command; the trainer picks up from `last.pt`.

  python scripts/round2_run.py probe  --limit-bytes 1500000000
  python scripts/round2_run.py all    --preset large --total-tokens 1200000000
  python scripts/round2_run.py train  --preset large --total-tokens 1200000000
  python scripts/round2_run.py sft    --preset large
  python scripts/round2_run.py samples
  python scripts/round2_run.py upload

The GitHub token is read from $GH_TOKEN and is never written to disk.
"""
import argparse
import json
import os
import subprocess
import sys
import threading
import time
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, ROOT)

PREP, SFTD, BASE, SFTRUN = "data/prepared", "data/sft", "runs/base", "runs/sft"
TOK = "data/base/tokenizer.json"
OWNER, REPO, TAG = "youssef-volt", "vipa-checkpoints", "round2"
API = "https://api.github.com"
MICRO = {"small": 8, "medium": 8, "large": 6, "xl": 3, "xxl": 1}
BLOCK = 1024
UPLOAD_FILES = [f"{BASE}/summary.json", f"{BASE}/train_log.jsonl", f"{BASE}/best.pt",
                f"{SFTRUN}/summary.json", f"{SFTRUN}/samples_compare.json",
                f"{SFTRUN}/best.pt", "runs/probe.json"]


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sh(cmd):
    log("$ " + " ".join(cmd))
    subprocess.run(cmd, check=True, cwd=ROOT)


# ---------------------------------------------------------------- release I/O

def _token():
    return os.environ.get("GH_TOKEN", "")


def _call(url, method="GET", data=None, ctype=None, raw=False):
    h = {"Authorization": "Bearer " + _token(), "User-Agent": "VIPA-AI/0.2",
         "Accept": "application/vnd.github+json"}
    if ctype:
        h["Content-Type"] = ctype
    req = urllib.request.Request(url, data=data, headers=h, method=method)
    with urllib.request.urlopen(req, timeout=900) as r:
        body = r.read()
    return body if raw else (json.loads(body) if body.strip() else {})


def release_id():
    for r in _call(f"{API}/repos/{OWNER}/{REPO}/releases?per_page=100"):
        if r["tag_name"] == TAG:
            return r["id"]
    r = _call(f"{API}/repos/{OWNER}/{REPO}/releases", "POST",
              json.dumps({"tag_name": TAG, "name": "round2",
                          "body": "VIPA AI round two: the bigger model"}).encode(),
              "application/json")
    return r["id"]


def _asset(rel, name):
    for a in _call(f"{API}/repos/{OWNER}/{REPO}/releases/{rel}/assets?per_page=100"):
        if a["name"] == name:
            return a
    return None


def put(rel, path, name=None):
    name = name or os.path.basename(path)
    old = _asset(rel, name)
    if old:
        _call(f"{API}/repos/{OWNER}/{REPO}/releases/assets/{old['id']}", "DELETE")
    data = open(path, "rb").read()
    _call(f"https://uploads.github.com/repos/{OWNER}/{REPO}/releases/{rel}/assets?name={name}",
          "POST", data, "application/octet-stream")
    log(f"uploaded {name} ({len(data)/1e6:.0f} MB)")


def get(name, dest):
    rel = release_id()
    a = _asset(rel, name)
    if not a:
        raise FileNotFoundError(f"no asset {name} in release {TAG}")
    os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
    data = _call(f"{API}/repos/{OWNER}/{REPO}/releases/assets/{a['id']}", raw=True)
    open(dest, "wb").write(data)
    log(f"downloaded {name} ({len(data)/1e6:.0f} MB) -> {dest}")


def start_uploader(paths, light=900, heavy=2700):
    """Background thread: push checkpoints to the release while training runs."""
    if not _token():
        log("no GH_TOKEN - artefacts stay on the Colab disk only")
        return None

    def loop():
        last = {}
        while True:
            for p in paths:
                if not os.path.exists(p):
                    continue
                every = heavy if os.path.basename(p).startswith("last") else light
                if time.time() - last.get(p, 0) < every or last.get(p) == os.path.getmtime(p):
                    continue
                try:
                    put(release_id(), p)
                    last[p] = time.time()
                except Exception as e:                      # noqa: BLE001
                    log(f"upload failed for {p}: {e}")
            time.sleep(120)

    t = threading.Thread(target=loop, daemon=True)
    t.start()
    log("uploader thread started")
    return t


# --------------------------------------------------------------------- stages

def stage_prep(args):
    if os.path.exists(f"{PREP}/train.bin"):
        log(f"corpus already prepared: {os.path.getsize(f'{PREP}/train.bin')//2:,} tokens")
        return
    sh([sys.executable, "data/build_dataset.py", "--source", "arz-wiki", "--download",
        "--limit-bytes", str(args.limit_bytes)])
    sh([sys.executable, "data/build_dataset.py", "--source", "tatoeba", "--download"])
    sh([sys.executable, "data/build_dataset.py", "--source", "split"])
    from vipa.data import prepare
    from vipa.tokenizer import BPETokenizer
    prepare(PREP, BPETokenizer.load(TOK), PREP)


def stage_probe(args):
    import torch
    from vipa.model import VIPA
    from vipa.train import PRESETS

    os.makedirs("runs", exist_ok=True)
    candidates = [("small", 8, None), ("medium", 8, None), ("large", 6, None),
                  ("xl", 3, None),
                  ("xxl", 1, dict(n_layer=24, n_head=16, n_embd=1024,
                                  block_size=BLOCK, vocab_size=16384))]

    def probe(name, micro, custom, accum=4, n=6):
        cfg = dict(custom) if custom else dict(PRESETS[name])
        try:
            model = VIPA(cfg).to("cuda")
            opt = torch.optim.AdamW(model.parameters(), lr=3e-4, betas=(0.9, 0.95),
                                    eps=1e-8, fused=True)
            scaler = torch.amp.GradScaler("cuda")
            x = torch.randint(0, cfg["vocab_size"], (micro, cfg["block_size"]), device="cuda")
            y = torch.randint(0, cfg["vocab_size"], (micro, cfg["block_size"]), device="cuda")

            def step():
                opt.zero_grad(set_to_none=True)
                for _ in range(accum):
                    with torch.autocast("cuda", dtype=torch.float16):
                        _, loss = model(x, y)
                        loss = loss / accum
                    scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()

            step()
            torch.cuda.synchronize()
            t0 = time.time()
            for _ in range(n):
                step()
            torch.cuda.synchronize()
            dt = (time.time() - t0) / n
            tps = micro * accum * cfg["block_size"] / dt
            params = model.num_params()
            out = dict(preset=name, params=params, micro=micro, accum=accum,
                       block=cfg["block_size"], sec_per_step=round(dt, 2),
                       tok_per_s=round(tps),
                       mfu_pct=round(6 * params * tps / 65e12 * 100, 1),
                       tokens_12h=round(tps * 12 * 3600 / 1e6),
                       tokens_24h=round(tps * 24 * 3600 / 1e6))
            del model, opt
            torch.cuda.empty_cache()
            return out
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            return dict(preset=name, params=None, error=f"OOM at micro {micro}")

    rows = []
    for name, micro, custom in candidates:
        r = probe(name, micro, custom)
        log(json.dumps(r))
        rows.append(r)
    json.dump(rows, open("runs/probe.json", "w"), indent=2)
    print()
    print("preset     params    tok/s    12h tokens   24h tokens   tokens/param @24h")
    for r in rows:
        if r.get("error"):
            print(f"{r['preset']:<9}  {r['error']}")
        else:
            print(f"{r['preset']:<9} {r['params']/1e6:7.1f}M {r['tok_per_s']:7,} "
                  f"{r['tokens_12h']:11,}M {r['tokens_24h']:10,}M "
                  f"{r['tokens_24h']*1e6/r['params']:8.1f}")
    return rows


def stage_train(args):
    micro = args.micro or MICRO[args.preset]
    tokens_per_step = micro * args.grad_accum * BLOCK
    steps = args.total_tokens // tokens_per_step
    os.makedirs(BASE, exist_ok=True)
    if not os.path.exists(f"{BASE}/last.pt") and _token():
        try:
            get("last.pt", f"{BASE}/last.pt")
        except Exception as e:                              # noqa: BLE001
            log(f"no resume checkpoint in the release: {e}")
    start_uploader([f"{BASE}/best.pt", f"{BASE}/last.pt", f"{BASE}/train_log.jsonl",
                    f"{BASE}/summary.json"])
    cmd = [sys.executable, "-m", "vipa.train", "--preset", args.preset,
           "--data", PREP, "--out-dir", BASE,
           "--max-steps", str(steps), "--micro-batch", str(micro),
           "--grad-accum", str(args.grad_accum), "--lr", "3e-4", "--warmup", "400",
           "--log-interval", "20", "--eval-interval", "200", "--save-interval", "200",
           "--amp", "fp16"]
    if os.path.exists(f"{BASE}/last.pt"):
        cmd.append("--resume")
    log(f"steps={steps:,} tokens={steps*tokens_per_step/1e6:.0f}M "
        f"tokens/step={tokens_per_step}")
    sh(cmd)


def stage_sft(args):
    micro = args.micro or MICRO[args.preset]
    sh([sys.executable, "data/build_sft.py", "--tokenizer", TOK, "--out-dir", SFTD,
        "--block-size", str(BLOCK), "--force"])
    init = f"{BASE}/best.pt" if os.path.exists(f"{BASE}/best.pt") else f"{BASE}/last.pt"
    start_uploader([f"{SFTRUN}/best.pt", f"{SFTRUN}/summary.json",
                    f"{SFTRUN}/samples_compare.json"])
    sh([sys.executable, "-m", "vipa.sft", "--init", init, "--tokenizer", TOK,
        "--sft-data", SFTD, "--lm-data", PREP, "--out-dir", SFTRUN,
        "--max-steps", str(args.sft_steps), "--lr", "1e-4", "--lm-mix", "0.5",
        "--micro-batch", str(micro), "--grad-accum", "2", "--eval-interval", "50",
        "--save-interval", "100", "--amp", "fp16"])


def stage_samples(args):
    best = f"{SFTRUN}/best.pt" if os.path.exists(f"{SFTRUN}/best.pt") else f"{SFTRUN}/last.pt"
    sh([sys.executable, "-m", "vipa.chat", "--base", f"{BASE}/best.pt", "--ckpt", best,
        "--tokenizer", TOK, "--prompts-file", "eval/arz_prompts.txt", "--tokens", "120",
        "--device", "cuda", "--out", f"{SFTRUN}/samples_compare.json"])
    rows = json.load(open(f"{SFTRUN}/samples_compare.json"))["rows"]
    for r in rows:
        print("Q:", r["prompt"])
        print("  BASE :", r["base"][0].replace("\n", " "))
        print("  TUNED:", r["tuned"][0].replace("\n", " "))
        print()


def stage_upload(args):
    if not _token():
        log("no GH_TOKEN - nothing uploaded")
        return
    rel = release_id()
    for p in UPLOAD_FILES + [f"{BASE}/last.pt", "runs/round2_plan.json"]:
        if os.path.exists(p):
            put(rel, p)
        else:
            log(f"missing {p}")


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["prep", "probe", "train", "sft", "samples",
                                     "upload", "all"])
    p.add_argument("--preset", default="large")
    p.add_argument("--limit-bytes", type=int, default=1_500_000_000)
    p.add_argument("--total-tokens", type=int, default=1_200_000_000)
    p.add_argument("--sft-steps", type=int, default=1500)
    p.add_argument("--micro", type=int, default=0)
    p.add_argument("--grad-accum", type=int, default=4)
    args = p.parse_args(argv)

    plan = dict(preset=args.preset, total_tokens=args.total_tokens,
                limit_bytes=args.limit_bytes, sft_steps=args.sft_steps,
                grad_accum=args.grad_accum, micro=args.micro or MICRO[args.preset],
                block=BLOCK, started=time.strftime("%Y-%m-%dT%H:%M:%S"))
    os.makedirs("runs", exist_ok=True)
    json.dump(plan, open("runs/round2_plan.json", "w"), indent=2)

    if args.stage in ("prep", "all"):
        stage_prep(args)
    if args.stage == "probe":
        stage_probe(args)
        return
    if args.stage in ("train", "all"):
        stage_train(args)
    if args.stage in ("sft", "all"):
        stage_sft(args)
    if args.stage in ("samples", "all"):
        stage_samples(args)
    if args.stage in ("upload", "all"):
        stage_upload(args)
    log("done: " + args.stage)


if __name__ == "__main__":
    main()
