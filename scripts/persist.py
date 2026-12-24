#!/usr/bin/env python3
"""Carry the VIPA round-two run between the Colab VM and the user's Google Drive.

A free Colab VM is thrown away when the session ends, so the only way to make a
two-day run out of it is to keep the state on Drive:

  from google.colab import drive; drive.mount('/content/drive')   # the user's click
  python scripts/persist.py save      # VM -> Drive, end of a session
  python scripts/persist.py restore   # Drive -> VM, start of a session
  python scripts/persist.py status

Only the files a resumed run needs are copied: the corpus bins, the instruction
windows, and the checkpoints.
"""
import os
import shutil
import sys
import time

DRIVE = "/content/drive/MyDrive/vipa-round2"
FILES = [
    "runs/round2_plan.json",
    "runs/probe.json",
    "runs/base/last.pt",
    "runs/base/best.pt",
    "runs/base/train_log.jsonl",
    "runs/base/summary.json",
    "runs/sft/best.pt",
    "runs/sft/summary.json",
    "runs/sft/samples_compare.json",
    "data/prepared/train.bin",
    "data/prepared/val.bin",
    "data/sft/train.tok",
    "data/sft/train.lbl",
    "data/sft/val.tok",
    "data/sft/val.lbl",
    "data/sft/meta.json",
]


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def size(path):
    return os.path.getsize(path) if os.path.exists(path) else 0


def save(force=False):
    if not os.path.isdir("/content/drive/MyDrive"):
        sys.exit("Drive is not mounted: run the mount cell first")
    saved = 0
    for rel in FILES:
        if not os.path.exists(rel):
            continue
        dst = os.path.join(DRIVE, rel)
        if not force and os.path.exists(dst) and size(dst) == size(rel):
            continue
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        t0 = time.time()
        shutil.copy2(rel, dst)
        saved += 1
        log(f"saved {rel} ({size(rel)/1e6:.0f} MB, {time.time()-t0:.0f}s)")
    log(f"save done: {saved} file(s) copied to {DRIVE}")


def restore(force=False):
    if not os.path.isdir(DRIVE):
        log(f"nothing on Drive at {DRIVE}")
        return
    got = 0
    for rel in FILES:
        src = os.path.join(DRIVE, rel)
        if not os.path.exists(src):
            continue
        if not force and os.path.exists(rel) and size(rel) == size(src):
            continue
        os.makedirs(os.path.dirname(rel) or ".", exist_ok=True)
        t0 = time.time()
        shutil.copy2(src, rel)
        got += 1
        log(f"restored {rel} ({size(rel)/1e6:.0f} MB, {time.time()-t0:.0f}s)")
    log(f"restore done: {got} file(s) from {DRIVE}")


def status():
    for rel in FILES:
        print(f"{rel:<34} vm={size(rel)/1e6:9.1f} MB   "
              f"drive={size(os.path.join(DRIVE, rel))/1e6:9.1f} MB")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "status"
    force = "--force" in sys.argv
    {"save": lambda: save(force), "restore": lambda: restore(force),
     "status": status}[cmd]()
