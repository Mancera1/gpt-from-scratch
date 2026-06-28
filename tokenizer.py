"""
tokenizer.py - tokenizers, from scratch.

Two options, both written without external tokenizer libraries:

  CharTokenizer - character-level. Trivial, instant, great for tiny corpora
                  like tinyshakespeare. Vocab = the unique characters.

  BPETokenizer  - byte-level Byte-Pair Encoding, the algorithm behind GPT-2's
                  tokenizer. Start from the 256 raw bytes, then repeatedly
                  merge the most frequent adjacent pair into a new token.
                  (kept minimal and readable.)
"""

import json
from collections import Counter


# Character-level

class CharTokenizer:
    def __init__(self, chars=None):
        self.chars = list(chars) if chars else []
        self.stoi = {c: i for i, c in enumerate(self.chars)}
        self.itos = {i: c for i, c in enumerate(self.chars)}

    @property
    def vocab_size(self):
        return len(self.chars)

    def train(self, text):
        self.chars = sorted(set(text))
        self.stoi = {c: i for i, c in enumerate(self.chars)}
        self.itos = {i: c for i, c in enumerate(self.chars)}
        return self

    def encode(self, text):
        # skip characters unseen at training time (keeps inference robust)
        return [self.stoi[c] for c in text if c in self.stoi]

    def decode(self, ids):
        return "".join(self.itos[i] for i in ids if i in self.itos)

    def save(self, path):
        with open(path, "w") as f:
            json.dump({"type": "char", "chars": self.chars}, f)

    @classmethod
    def load(cls, path):
        with open(path) as f:
            data = json.load(f)
        return cls(chars=data["chars"])


# Byte-level BPE

def _get_stats(ids, counts=None):
    counts = Counter() if counts is None else counts
    for a, b in zip(ids, ids[1:]):
        counts[(a, b)] += 1
    return counts


def _merge(ids, pair, new_id):
    out, i = [], 0
    while i < len(ids):
        if i < len(ids) - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


class BPETokenizer:
    def __init__(self):
        self.merges = {}          # (int, int) -> int
        self.vocab = {i: bytes([i]) for i in range(256)}

    @property
    def vocab_size(self):
        return len(self.vocab)

    def train(self, text, vocab_size, verbose=False):
        assert vocab_size >= 256
        num_merges = vocab_size - 256
        ids = list(text.encode("utf-8"))

        self.merges = {}
        self.vocab = {i: bytes([i]) for i in range(256)}
        for m in range(num_merges):
            stats = _get_stats(ids)
            if not stats:
                break
            pair = max(stats, key=stats.get)
            new_id = 256 + m
            ids = _merge(ids, pair, new_id)
            self.merges[pair] = new_id
            self.vocab[new_id] = self.vocab[pair[0]] + self.vocab[pair[1]]
            if verbose:
                print(f"merge {m + 1}/{num_merges}: {pair} -> {new_id} ({stats[pair]}x)")
        return self

    def encode(self, text):
        ids = list(text.encode("utf-8"))
        while len(ids) >= 2:
            stats = _get_stats(ids)
            # merge the pair with the lowest merge index that still applies
            pair = min(stats, key=lambda p: self.merges.get(p, float("inf")))
            if pair not in self.merges:
                break
            ids = _merge(ids, pair, self.merges[pair])
        return ids

    def decode(self, ids):
        data = b"".join(self.vocab[i] for i in ids)
        return data.decode("utf-8", errors="replace")

    def save(self, path):
        # store merges as a list to keep ordering; keys as "a,b"
        merges = [[a, b, idx] for (a, b), idx in self.merges.items()]
        with open(path, "w") as f:
            json.dump({"type": "bpe", "merges": merges}, f)

    @classmethod
    def load(cls, path):
        with open(path) as f:
            data = json.load(f)
        tok = cls()
        tok.merges = {(a, b): idx for a, b, idx in data["merges"]}
        for (a, b), idx in tok.merges.items():
            tok.vocab[idx] = tok.vocab[a] + tok.vocab[b]
        return tok


def load_tokenizer(path):
    """Load either tokenizer type by peeking at the saved 'type' field."""
    with open(path) as f:
        kind = json.load(f).get("type")
    return CharTokenizer.load(path) if kind == "char" else BPETokenizer.load(path)
