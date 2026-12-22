#!/usr/bin/env python3
"""VIPA AI - dataset builder.

Turns public Arabic text sources into a clean plain-text corpus for training.

Sources (see data/sources.md for licence and provenance):
  arz-wiki   Egyptian Arabic Wikipedia dump  (CC BY-SA 4.0)
  ar-wiki    Standard Arabic Wikipedia dump  (CC BY-SA 4.0)  [optional MSA mix]
  tatoeba    Tatoeba Egyptian Arabic sentences (CC BY 2.0 FR)

Usage:
  python data/build_dataset.py --source arz-wiki --download
  python data/build_dataset.py --source arz-wiki --dump data/raw/arzwiki.xml --limit-bytes 400000000
  python data/build_dataset.py --source tatoeba --download
  python data/build_dataset.py --source arz-wiki --from-prepared   # just re-split

The wiki path is a streaming XML reader: it never loads the whole dump in RAM,
so it runs on a 1 GB machine and on Colab alike.
"""
import argparse
import bz2
import hashlib
import os
import re
import sys
import time
import unicodedata
import urllib.request
import xml.etree.ElementTree as ET

WIKI = {
    "arz-wiki": ("https://dumps.wikimedia.org/arzwiki/latest/arzwiki-latest-pages-articles.xml.bz2",
                 "arzwiki-latest-pages-articles.xml.bz2"),
    "ar-wiki": ("https://dumps.wikimedia.org/arwiki/latest/arwiki-latest-pages-articles.xml.bz2",
                "arwiki-latest-pages-articles.xml.bz2"),
}
TATOEBA = "https://downloads.tatoeba.org/exports/per_language/arz/arz_sentences.tsv.bz2"
UA = "VIPA-AI/0.1 (corpus builder; https://github.com/youssef-volt/vipa-model)"

ARABIC = re.compile(r"[\u0600-\u06FF]")
LATIN = re.compile(r"[A-Za-z]")
URL = re.compile(r"https?://|www\.", re.I)
TAG = re.compile(r"<[^>]{1,300}>")
COMMENT = re.compile(r"<!--.*?-->", re.S)
REF = re.compile(r"<ref[^>]*/>|<ref[^>]*>.*?</ref>", re.S | re.I)
LINK_WITH_TEXT = re.compile(r"\[\[([^\]\|]+)\|([^\]]+)\]\]")
LINK = re.compile(r"\[\[([^\]]+)\]\]")
EXT_LINK = re.compile(r"\[https?://[^\]]*\]")
HEADING = re.compile(r"^=+\s*(.*?)\s*=+$")
QUOTES = re.compile(r"'{2,}")
SPACES = re.compile(r"[ \t\u00a0\u200b\u200e\u200f]+")
BAD_LINE = ("{{", "}}", "{|", "|}", "|-", "[[ملف:", "[[File:", "[[تصنيف:", "[[Category:",
            "[[قالب:", "[[Template:", "[[en:", "[[commons:", "<", ">", "__", "~~~~")
LIST_START = ("*", "#", ";", ":", "|", "!")


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def download(url, path):
    if os.path.exists(path) and os.path.getsize(path) > 0:
        log(f"already have {path} ({os.path.getsize(path)/1e6:.1f} MB)")
        return path
    os.makedirs(os.path.dirname(path), exist_ok=True)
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
            if total and got % (50 << 20) < (1 << 20):
                log(f"  {got/1e6:.0f}/{total/1e6:.0f} MB")
    os.replace(tmp, path)
    log(f"saved {path} ({os.path.getsize(path)/1e6:.1f} MB)")
    return path


def clean_wikitext(raw):
    """Return prose lines from one article's wikitext."""
    txt = COMMENT.sub(" ", raw)
    txt = REF.sub(" ", txt)
    txt = TAG.sub(" ", txt)
    out = []
    for line in txt.split("\n"):
        line = line.strip()
        if not line or line.startswith(LIST_START):
            continue
        if any(b in line for b in BAD_LINE):
            continue
        line = HEADING.sub(lambda m: "" if len(m.group(1)) < 40 else m.group(1), line)
        line = EXT_LINK.sub(" ", line)
        line = LINK_WITH_TEXT.sub(r"\2", line)
        line = LINK.sub(r"\1", line)
        line = QUOTES.sub("", line)
        line = SPACES.sub(" ", line).strip()
        if len(line) < 40 or URL.search(line):
            continue
        letters = len(ARABIC.findall(line))
        if letters < 20:
            continue
        if LATIN.search(line) and len(LATIN.findall(line)) > letters * 0.5:
            continue
        if letters < len(line.replace(" ", "")) * 0.55:
            continue
        out.append(line)
    return out


def iter_wiki_pages(xml_path, limit_bytes=0):
    """Stream <page> elements from a (possibly huge) MediaWiki XML dump."""
    opened = bz2.open if xml_path.endswith(".bz2") else open
    start = time.time()
    with opened(xml_path, "rb") as f:
        ctx = ET.iterparse(f, events=("end",))
        for _, elem in ctx:
            if elem.tag.endswith("page"):
                title = elem.findtext("{*}title") or ""
                ns = elem.findtext("{*}ns") or "0"
                redirect = elem.find("{*}redirect") is not None
                text = elem.findtext("{*}revision/{*}text") or ""
                elem.clear()
                if ns != "0" or redirect or not text:
                    continue
                yield title, text
            if limit_bytes and f.tell() > limit_bytes:
                break
    log(f"xml scan finished in {time.time()-start:.0f}s")


def build_wiki(args):
    if args.dump:
        path = args.dump
    else:
        url, name = WIKI[args.source]
        path = download(url, os.path.join(args.raw_dir, name))
    out_path = os.path.join(args.out_dir, f"{args.source}.txt")
    os.makedirs(args.out_dir, exist_ok=True)
    seen = set()
    pages = kept_lines = chars = 0
    t0 = time.time()
    with open(out_path, "w", encoding="utf-8") as out:
        for title, text in iter_wiki_pages(path, args.limit_bytes):
            pages += 1
            lines = clean_wikitext(text)
            for line in lines:
                h = hashlib.blake2b(line.encode(), digest_size=8).digest()
                if h in seen:
                    continue
                seen.add(h)
                out.write(line + "\n")
                kept_lines += 1
                chars += len(line) + 1
            if pages % 20000 == 0:
                log(f"pages {pages:,} lines {kept_lines:,} chars {chars/1e6:.1f}M "
                    f"({chars/max(1,time.time()-t0)/1e3:.0f}k chars/s)")
    log(f"{args.source}: {pages:,} pages -> {kept_lines:,} lines, {chars/1e6:.1f}M chars "
        f"in {time.time()-t0:.0f}s -> {out_path}")
    return out_path


def build_tatoeba(args):
    path = download(TATOEBA, os.path.join(args.raw_dir, "arz_sentences.tsv.bz2"))
    out_path = os.path.join(args.out_dir, "tatoeba_arz.txt")
    os.makedirs(args.out_dir, exist_ok=True)
    n = chars = 0
    with bz2.open(path, "rt", encoding="utf-8") as f, open(out_path, "w", encoding="utf-8") as out:
        for row in f:
            parts = row.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            sent = SPACES.sub(" ", unicodedata.normalize("NFC", parts[2])).strip()
            sent = sent.replace("\u200f", "").replace("\u200e", "")
            if len(ARABIC.findall(sent)) < 8:
                continue
            out.write(sent + "\n")
            n += 1
            chars += len(sent) + 1
    log(f"tatoeba: {n:,} sentences, {chars/1e3:.0f}k chars -> {out_path}")
    return out_path


def split_files(args, files):
    """Concatenate the prepared files and make a train/val split by line block."""
    os.makedirs(args.out_dir, exist_ok=True)
    lines = []
    for f in files:
        with open(f, encoding="utf-8") as fh:
            lines.extend(fh.read().split("\n"))
    lines = [l for l in lines if l]
    n_val = max(200, int(len(lines) * args.val_frac))
    val, train = lines[:n_val], lines[n_val:]
    tr = os.path.join(args.out_dir, "train.txt")
    va = os.path.join(args.out_dir, "val.txt")
    with open(tr, "w", encoding="utf-8") as f:
        f.write("\n".join(train) + "\n")
    with open(va, "w", encoding="utf-8") as f:
        f.write("\n".join(val) + "\n")
    ctr = sum(len(l) + 1 for l in train)
    cva = sum(len(l) + 1 for l in val)
    log(f"split: train {len(train):,} lines / {ctr/1e6:.2f}M chars | "
        f"val {len(val):,} lines / {cva/1e6:.2f}M chars")
    log(f"rough token estimate (chars/3.2): train ~{ctr/3.2/1e6:.1f}M tokens")
    return tr, va


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", default="arz-wiki", choices=["arz-wiki", "ar-wiki", "tatoeba", "split"])
    p.add_argument("--dump", help="use this local dump file instead of downloading")
    p.add_argument("--download", action="store_true", help="download the source if missing")
    p.add_argument("--limit-bytes", type=int, default=0, help="read only the first N bytes of the XML")
    p.add_argument("--raw-dir", default="data/raw")
    p.add_argument("--out-dir", default="data/prepared")
    p.add_argument("--val-frac", type=float, default=0.005)
    args = p.parse_args()

    if args.source == "tatoeba":
        build_tatoeba(args)
    elif args.source == "split":
        files = [os.path.join(args.out_dir, f) for f in sorted(os.listdir(args.out_dir))
                 if f.endswith(".txt") and not f.startswith(("train", "val", "corpus"))]
        if not files:
            sys.exit("no prepared .txt files to split")
        split_files(args, files)
    else:
        build_wiki(args)


if __name__ == "__main__":
    main()
