"""VIPA AI tokenizer: a byte-level BPE trained from scratch.

No `tokenizers`, no `sentencepiece`, no downloaded vocabulary. The merges are
learned from our own corpus and saved as a small JSON file next to the model.

Why byte level: Arabic has many orthographic variants (أ إ آ ا, ة ه, ى ي) and a
byte-level vocabulary can never hit an unknown token, so nothing the user types
is ever dropped.
"""
import json
import re
import time
from collections import Counter, defaultdict

# Split into chunks: whitespace, digits, letter-runs, everything else.
PRETOK = re.compile(r"\s+|[0-9]+|[^\W\d_]+|[^\w\s]+", re.UNICODE)


class BPETokenizer:
    def __init__(self, merges=None):
        self.merges = merges or []          # list of (id_a, id_b) in learned order
        self.vocab = {i: bytes([i]) for i in range(256)}
        self.ranks = {}
        self._rebuild()

    def _rebuild(self):
        self.vocab = {i: bytes([i]) for i in range(256)}
        self.ranks = {}
        for i, (a, b) in enumerate(self.merges):
            self.vocab[256 + i] = self.vocab[a] + self.vocab[b]
            self.ranks[(a, b)] = i

    @property
    def vocab_size(self):
        return len(self.vocab)

    # ---------------------------------------------------------------- training
    @staticmethod
    def train(text, vocab_size, verbose=True, log_every=500):
        assert vocab_size >= 256
        t0 = time.time()
        word_freq = Counter()
        for chunk in PRETOK.findall(text):
            word_freq[tuple(chunk.encode("utf-8"))] += 1

        words = [list(w) for w in word_freq]
        freqs = list(word_freq.values())
        del word_freq

        pair_count = Counter()
        pair_words = defaultdict(set)
        for i, w in enumerate(words):
            f = freqs[i]
            for p in zip(w, w[1:]):
                pair_count[p] += f
                pair_words[p].add(i)

        import heapq
        heap = [(-c, p) for p, c in pair_count.items()]
        heapq.heapify(heap)

        merges = []
        while len(merges) < vocab_size - 256:
            pair = None
            while heap:
                negc, p = heapq.heappop(heap)
                if pair_count.get(p, 0) == -negc and -negc > 0:
                    pair = p
                    break
            if pair is None:
                break
            new_id = 256 + len(merges)
            merges.append(pair)
            affected = list(pair_words.pop(pair, ()))
            pair_count.pop(pair, None)
            for i in affected:
                w, f = words[i], freqs[i]
                # decrement pairs that disappear
                for p in zip(w, w[1:]):
                    pair_count[p] -= f
                    s = pair_words.get(p)
                    if s is not None:
                        s.discard(i)
                # merge
                out, j = [], 0
                while j < len(w):
                    if j < len(w) - 1 and w[j] == pair[0] and w[j + 1] == pair[1]:
                        out.append(new_id)
                        j += 2
                    else:
                        out.append(w[j])
                        j += 1
                words[i] = out
                for p in zip(out, out[1:]):
                    pair_count[p] += f
                    pair_words[p].add(i)
            # push the pairs that changed back onto the heap
            for i in affected:
                for p in zip(words[i], words[i][1:]):
                    heapq.heappush(heap, (-pair_count[p], p))
            if verbose and (len(merges) % log_every == 0 or len(merges) < 5):
                print(f"  merges {len(merges)}/{vocab_size-256} "
                      f"({time.time()-t0:.0f}s) top pair {pair} count {(-negc)}", flush=True)
        tok = BPETokenizer(merges)
        if verbose:
            print(f"  trained {len(merges)} merges on {len(words):,} unique words "
                  f"in {time.time()-t0:.0f}s", flush=True)
        return tok

    # ---------------------------------------------------------------- encoding
    def _merge_chunk(self, ids):
        if len(ids) < 2:
            return ids
        while True:
            best = None
            for p in zip(ids, ids[1:]):
                r = self.ranks.get(p)
                if r is not None and (best is None or r < best[0]):
                    best = (r, p)
            if best is None:
                return ids
            _, pair = best
            out, i = [], 0
            while i < len(ids):
                if i < len(ids) - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
                    out.append(256 + self.ranks[pair])
                    i += 2
                else:
                    out.append(ids[i])
                    i += 1
            ids = out

    def encode(self, text):
        ids = []
        for chunk in PRETOK.findall(text):
            ids.extend(self._merge_chunk(list(chunk.encode("utf-8"))))
        return ids

    def decode(self, ids):
        b = b"".join(self.vocab[i] for i in ids)
        return b.decode("utf-8", errors="replace")

    # ------------------------------------------------------------ persistence
    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"format": "vipa-bpe-v1", "merges": [list(m) for m in self.merges]}, f)
        return path

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        if d.get("format") != "vipa-bpe-v1":
            raise ValueError("not a VIPA tokenizer file")
        return cls([tuple(m) for m in d["merges"]])


def estimate_tokens(text):
    """Cheap pre-tokenizer-level estimate, used for planning before training."""
    return sum(len(c.encode("utf-8")) for c in PRETOK.findall(text))
