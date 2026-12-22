"""VIPA AI data pipeline: text -> token ids -> training batches."""
import os

import numpy as np
import torch

DTYPES = {4096: np.uint16, 16384: np.uint16, 65536: np.uint16}


def encode_file(path, tokenizer, out_path, log_every=20_000_000, label=""):
    """Tokenize a text file straight to disk, 1M chars at a time.

    Streaming keeps RAM flat: the full Egyptian corpus is ~365M chars and must
    never be held as a Python list of ints (that would be ~6 GB).
    """
    total = 0
    done = 0
    seen_chars = 0
    with open(path, encoding="utf-8") as f, open(out_path, "wb") as out:
        buf = []
        buf_chars = 0
        for line in f:
            buf.append(line)
            buf_chars += len(line)
            if buf_chars >= 1_000_000:
                ids = tokenizer.encode("".join(buf))
                np.array(ids, dtype=np.uint16).tofile(out)
                total += len(ids)
                seen_chars += buf_chars
                buf, buf_chars = [], 0
                if log_every and seen_chars >= done + log_every:
                    done = seen_chars
                    print(f"  {label}: {seen_chars/1e6:.0f}M chars -> "
                          f"{total/1e6:.1f}M tokens", flush=True)
        if buf:
            ids = tokenizer.encode("".join(buf))
            np.array(ids, dtype=np.uint16).tofile(out)
            total += len(ids)
            seen_chars += buf_chars
    print(f"  {label}: {seen_chars/1e6:.1f}M chars -> {total/1e6:.2f}M tokens "
          f"({seen_chars/max(total,1):.2f} chars/token) -> {out_path}", flush=True)
    return total, seen_chars


def prepare(data_dir, tokenizer, out_dir, force=False):
    """Build train.bin / val.bin from prepared text files."""
    os.makedirs(out_dir, exist_ok=True)
    counts = {}
    for split in ("train", "val"):
        src = os.path.join(data_dir, f"{split}.txt")
        dst = os.path.join(out_dir, f"{split}.bin")
        if os.path.exists(dst) and not force:
            n = os.path.getsize(dst) // 2
            counts[split] = n
            print(f"  {dst} exists ({n:,} tokens), skipping")
            continue
        n, chars = encode_file(src, tokenizer, dst, label=split)
        counts[split] = n
    print(f"  dataset ready: {counts.get('train', 0):,} train tokens, "
          f"{counts.get('val', 0):,} val tokens", flush=True)
    return counts


class BinDataset:
    def __init__(self, bin_dir, split, block_size, device="cpu"):
        self.path = os.path.join(bin_dir, f"{split}.bin")
        self.data = np.memmap(self.path, dtype=np.uint16, mode="r")
        self.block_size = block_size
        self.device = device

    def __len__(self):
        return max(1, len(self.data) - self.block_size - 1)

    def get_batch(self, batch_size, generator=None):
        ix = torch.randint(len(self) - 1, (batch_size,), generator=generator)
        x = torch.stack([torch.from_numpy(self.data[i:i + self.block_size].astype(np.int64))
                         for i in ix])
        y = torch.stack([torch.from_numpy(self.data[i + 1:i + 1 + self.block_size].astype(np.int64))
                         for i in ix])
        if self.device.startswith("cuda"):
            x, y = x.pin_memory().to(self.device, non_blocking=True), \
                   y.pin_memory().to(self.device, non_blocking=True)
        return x, y
