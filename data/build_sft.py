#!/usr/bin/env python3
"""VIPA AI - instruction-tuning data builder.

One source: the Aya Dataset (Cohere Labs), licence Apache-2.0, prompts and
completions written by human annotators (the `annotation_type` column says
`original-annotations` or `re-annotations`, never machine generated).

We keep the two Arabic varieties that matter for VIPA:

  arz  Egyptian Arabic   - the whole point of the project, upweighted
  arb  Modern Standard   - the only Arabic instruction data that exists in bulk

Nothing here is synthesised by another model: every prompt and every answer in
the output file was written by a person. See data/sft-sources.md.

Output (all under --out-dir, default data/sft):

  train.tok / train.lbl   flat uint16 token ids / int32 labels (-1 = not scored)
  val.tok   / val.lbl     same, held out
  train.txt / val.txt     the same examples rendered as text, to read by eye
  meta.json               counts, languages, template, settings

Windows are fixed at --block-size tokens, each packed with whole examples, so
every window has at least one scored token and the trainer can index window i
at token i*block_size.

  python data/build_sft.py --tokenizer data/base/tokenizer.json
"""
import argparse
import hashlib
import json
import os
import re
import sys
import time
import unicodedata
import urllib.request

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vipa import chatfmt                                    # noqa: E402
from vipa.tokenizer import BPETokenizer                     # noqa: E402

DATASET = "CohereLabs/aya_dataset"
PARQUET = ("https://huggingface.co/datasets/CohereLabs/aya_dataset/resolve/main/"
           "data/train-00000-of-00001.parquet")
META_API = "https://huggingface.co/api/datasets/CohereLabs/aya_dataset"
UA = "VIPA-AI/0.1 (instruction-tuning data; https://github.com/youssef-volt/vipa-model)"
LICENCE = "apache-2.0"

# how many held-out examples per variety, and how often the Egyptian ones
# repeat in the training stream
VAL_COUNT = {"arz": 40, "arb": 250}
DEFAULT_REPEAT = {"arz": 4, "arb": 1}

ARABIC = re.compile(r"[\u0600-\u06FF]")
LATIN = re.compile(r"[A-Za-z]")
URL = re.compile(r"https?://|www\.", re.I)
SPACES = re.compile(r"[ \t\u00a0]+")
HIDDEN = dict.fromkeys(map(ord, "\u200b\u200c\u200d\u200e\u200f\u202a\u202b\u202c"), None)
# Prompts that ask the model to continue or complete a passage. They teach the
# exact habit we are trying to break - carrying on with text instead of
# answering - so they are dropped rather than relabelled.
CONTINUE = re.compile(r"(اكمل|أكمل|كمل|أتم|اتم|اكتب كمالة|تكملة|الفقرة التالية|النص التالي)")


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def download(url, path):
    if os.path.exists(path) and os.path.getsize(path) > 0:
        log(f"already have {path} ({os.path.getsize(path)/1e6:.0f} MB)")
        return path
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    log(f"downloading {url}")
    tmp = path + ".part"
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        got = 0
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
            got += len(chunk)
            if total and got % (20 << 20) < (1 << 20):
                log(f"  {got/1e6:.0f}/{total/1e6:.0f} MB")
    os.replace(tmp, path)
    log(f"saved {path} ({os.path.getsize(path)/1e6:.0f} MB)")
    return path


def dataset_revision():
    try:
        req = urllib.request.Request(META_API, headers={"User-Agent": UA})
        with urllib.request.urlopen(req, timeout=30) as r:
            return json.loads(r.read().decode()).get("sha", "")
    except Exception as e:                                     # noqa: BLE001
        log(f"could not read the dataset revision ({e}); recording it as unknown")
        return "unknown"


def clean(text):
    text = unicodedata.normalize("NFC", text or "").translate(HIDDEN)
    return SPACES.sub(" ", text).strip()


def usable(prompt, target):
    """Is this pair clean enough to train on? Returns (ok, reason)."""
    if len(prompt) < 4 or len(target) < 12:
        return False, "short"
    if len(prompt) > 1200 or len(target) > 1200:
        return False, "long"
    if URL.search(prompt) or URL.search(target):
        return False, "url"
    letters = len(ARABIC.findall(target))
    body = len(target.replace(" ", ""))
    if letters < body * 0.6:
        return False, "not-arabic"
    if len(LATIN.findall(target)) > letters * 0.4:
        return False, "latin"
    if CONTINUE.search(prompt):
        return False, "continuation-task"
    return True, ""


def load_pairs(parquet_path, codes):
    """Stream the parquet and keep the Arabic rows we want."""
    import pyarrow.parquet as pq

    keep = {c: [] for c in codes}
    dropped = {}
    seen = set()
    pf = pq.ParquetFile(parquet_path)
    cols = ["inputs", "targets", "language", "language_code", "annotation_type"]
    for batch in pf.iter_batches(batch_size=20000, columns=cols):
        d = batch.to_pydict()
        for i, code in enumerate(d["language_code"]):
            if code not in keep:
                continue
            prompt, target = clean(d["inputs"][i]), clean(d["targets"][i])
            ok, why = usable(prompt, target)
            if not ok:
                dropped[why] = dropped.get(why, 0) + 1
                continue
            h = hashlib.blake2b((prompt + "\x00" + target).encode(),
                                digest_size=8).digest()
            if h in seen:
                dropped["duplicate"] = dropped.get("duplicate", 0) + 1
                continue
            seen.add(h)
            keep[code].append(dict(prompt=prompt, target=target,
                                   language=d["language"][i],
                                   annotation_type=d["annotation_type"][i],
                                   h=h.hex()))
    return keep, dropped


HARAKAT = re.compile(r"[\u064b-\u0652]")
NONWORD = re.compile(r"[^\w\u0600-\u06FF]+")


def norm_key(text):
    """Compare prompts and answers the way a person would: no harakat, no punctuation."""
    text = unicodedata.normalize("NFKC", text)
    text = HARAKAT.sub("", text)
    text = NONWORD.sub(" ", text)
    return " ".join(text.split()).lower()


def split(keep):
    """Split by prompt, not by row.

    Aya often carries the same question twice (an `original-annotations` row and
    a `re-annotations` row with a slightly different answer). Splitting rows
    individually put those twins on both sides of the split, and the first run on
    the T4 showed exactly what that does: a validation loss of 0.04, which is not
    generalisation, it is the answer being in the training set. So every row that
    shares a normalised prompt goes to the same side, and a validation answer
    that appears word for word in training is dropped.
    """
    train, val = {}, {}
    for code, rows in keep.items():
        groups = {}
        for r in rows:
            groups.setdefault(norm_key(r["prompt"]), []).append(r)
        keys = sorted(groups, key=lambda k: hashlib.blake2b(k.encode(),
                                                            digest_size=8).digest())
        want = min(VAL_COUNT.get(code, 100), max(0, len(rows) // 10))
        v, t, count = [], [], 0
        for k in keys:
            if count < want:
                v.extend(groups[k])
                count += len(groups[k])
            else:
                t.extend(groups[k])
        train[code], val[code] = t, v

    train_targets = {norm_key(r["target"]) for rows in train.values() for r in rows}
    for code in val:
        kept = [r for r in val[code] if norm_key(r["target"]) not in train_targets]
        if len(kept) != len(val[code]):
            log(f"{code}: dropped {len(val[code]) - len(kept)} val rows whose answer "
                f"also appears in train")
        val[code] = kept
    return train, val


def overlap(train, val):
    """How much of the validation set is also in training. Must be zero."""
    tp = {norm_key(r["prompt"]) for rows in train.values() for r in rows}
    tt = {norm_key(r["target"]) for rows in train.values() for r in rows}
    vp = sum(1 for rows in val.values() for r in rows if norm_key(r["prompt"]) in tp)
    vt = sum(1 for rows in val.values() for r in rows if norm_key(r["target"]) in tt)
    return vp, vt


def render(rows, tok, block_size, repeat, rng, label):
    """Pack examples into fixed windows of (tokens, labels)."""
    examples = []
    for code, items in rows.items():
        for _ in range(repeat.get(code, 1)):
            examples.extend(items)
    rng.shuffle(examples)

    pad = tok.encode("\n")[0]
    tok_out, lbl_out, windows = [], [], 0
    cur_t, cur_l = [], []
    dropped_long = 0
    for ex in examples:
        p_ids = tok.encode(chatfmt.prompt_text(ex["prompt"]))
        if len(p_ids) >= block_size - 8:
            dropped_long += 1
            continue
        r_ids = tok.encode(chatfmt.response_text(ex["target"]))
        budget = block_size - len(p_ids)
        if len(r_ids) > budget:
            r_ids = r_ids[:budget]
        ids = p_ids + r_ids
        lbl = [-1] * len(p_ids) + list(r_ids)
        if cur_t and len(cur_t) + len(ids) > block_size:
            tok_out.extend(cur_t + [pad] * (block_size - len(cur_t)))
            lbl_out.extend(cur_l + [-1] * (block_size - len(cur_l)))
            windows += 1
            cur_t, cur_l = [], []
        cur_t.extend(ids)
        cur_l.extend(lbl)
    if cur_t:
        tok_out.extend(cur_t + [pad] * (block_size - len(cur_t)))
        lbl_out.extend(cur_l + [-1] * (block_size - len(cur_l)))
        windows += 1

    tok_arr = np.array(tok_out, dtype=np.uint16)
    lbl_arr = np.array(lbl_out, dtype=np.int32)
    assert len(tok_arr) == len(lbl_arr) == windows * block_size
    scored = int((lbl_arr >= 0).sum())
    log(f"{label}: {len(examples):,} examples -> {windows:,} windows x {block_size} "
        f"= {len(tok_arr)/1e6:.2f}M tokens, {scored/1e6:.2f}M scored "
        f"({100*scored/max(1,len(lbl_arr)):.0f}%), {dropped_long} prompts too long")
    return tok_arr, lbl_arr, len(examples), scored


def write_text(path, rows, tok):
    """The same data as readable text, so a person can check the template."""
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for code, items in rows.items():
            for ex in items:
                f.write(f"### {code} [{ex['annotation_type']}]\n")
                f.write(chatfmt.example_text(ex["prompt"], ex["target"]) + "\n\n")
                n += 1
    log(f"wrote {n:,} examples to {path}")


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--tokenizer", default="data/base/tokenizer.json")
    p.add_argument("--out-dir", default="data/sft")
    p.add_argument("--raw-dir", default="data/raw")
    p.add_argument("--codes", default="arz,arb")
    p.add_argument("--block-size", type=int, default=512)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--force", action="store_true")
    args = p.parse_args(argv)

    codes = [c.strip() for c in args.codes.split(",") if c.strip()]
    os.makedirs(args.out_dir, exist_ok=True)
    meta_path = os.path.join(args.out_dir, "meta.json")
    if os.path.exists(meta_path) and not args.force:
        log(f"{meta_path} exists; pass --force to rebuild")
        return json.load(open(meta_path, encoding="utf-8"))

    tok = BPETokenizer.load(args.tokenizer)
    log(f"tokenizer {args.tokenizer}: vocab {tok.vocab_size}")

    parquet = download(PARQUET, os.path.join(args.raw_dir, "aya_train.parquet"))
    revision = dataset_revision()
    log(f"{DATASET} revision {revision or 'unknown'}")

    keep, dropped = load_pairs(parquet, codes)
    for code in codes:
        log(f"{code}: {len(keep[code]):,} usable pairs")
    log(f"dropped: {dropped}")

    train, val = split(keep)
    vp, vt = overlap(train, val)
    log(f"val leakage check: {vp} prompts and {vt} answers of the val set also "
        f"appear in train")
    if vp or vt:
        raise SystemExit("refusing to build: the validation set is in the training set")
    rng = np.random.default_rng(args.seed)

    t_tok, t_lbl, n_train, scored_train = render(
        train, tok, args.block_size, DEFAULT_REPEAT, rng, "train")
    v_tok, v_lbl, n_val, scored_val = render(
        val, tok, args.block_size, {c: 1 for c in val}, rng, "val")

    t_tok.tofile(os.path.join(args.out_dir, "train.tok"))
    t_lbl.tofile(os.path.join(args.out_dir, "train.lbl"))
    v_tok.tofile(os.path.join(args.out_dir, "val.tok"))
    v_lbl.tofile(os.path.join(args.out_dir, "val.lbl"))
    write_text(os.path.join(args.out_dir, "train.txt"), train, tok)
    write_text(os.path.join(args.out_dir, "val.txt"), val, tok)

    meta = dict(
        source=DATASET, licence=LICENCE, url=PARQUET, revision=revision,
        built_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        codes=codes,
        pairs={c: len(keep[c]) for c in codes},
        val_pairs={c: len(val[c]) for c in codes},
        train_examples=n_train, val_examples=n_val,
        train_scored_tokens=scored_train, val_scored_tokens=scored_val,
        repeat=DEFAULT_REPEAT, block_size=args.block_size, seed=args.seed,
        val_prompt_overlap=vp, val_target_overlap=vt,
        template=dict(user=chatfmt.USER, assistant=chatfmt.ASSIST, end=chatfmt.END),
        dropped=dropped,
        note=("Prompts and answers are human-written Aya annotations; no text here "
              "was generated by another model."),
    )
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    log(f"wrote {meta_path}")
    return meta


if __name__ == "__main__":
    main()
