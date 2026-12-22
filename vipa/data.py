"""VIPA AI data pipeline: text -> token ids -> training batches."""
import os

import numpy as np
import torch

DTYPES = {4096: np.uint16, 16384: np.uint16, 65536: np.uint16}


def encode_file(path, tokenizer, log_every=2_000_000, label=""):
    """Tokenize a text file into a uint16 array (one id per token)."""
    ids = []
    with open(path, encoding="utf-8") as f:
        chunk = ""
        done = 0
        for line in f:
            chunk += line
            if len(chunk) >= 1_000_000:
                ids.extend(tokenizer.encode(chunk))
                done += len(chunk)
                chunk = ""
                if log_every and done % log_every < 1_000_000:
                    print(f"  {label}: {done/1e6:.0f}M chars -> {len(ids)/1e6:.1f}M tokens",
                          flush=True)
        if chunk:
            ids.extend(tokenizer.encode(chunk))
    return np.array(ids, dtype=np.uint16)


def prepare(data_dir, tokenizer, out_dir, force=False):
    """Build train.bin / val.bin from prepared text files."""
    os.makedirs(out_dir, exist_ok=True)
    for split in ("train", "val"):
        src = os.path.join(data_dir, f"{split}.txt")
        dst = os.path.join(out_dir, f"{split}.bin")
        if os.path.exists(dst) and not force:
            print(f"  {dst} exists, skipping")
            continue
        arr = encode_file(src, tokenizer, label=split)
        arr.tofile(dst)
        print(f"  {split}: {len(arr):,} tokens -> {dst}")
    return out_dir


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
