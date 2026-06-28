"""
prepare_data.py - download a corpus, tokenize it, write train/val bins.

Defaults to tinyshakespeare with a character-level tokenizer so the whole
pipeline runs in seconds on a laptop. Pass --tokenizer bpe to train a
byte-level BPE instead.

    python prepare_data.py                      # char-level tinyshakespeare
    python prepare_data.py --tokenizer bpe --vocab_size 1024

Outputs (into ./data):
    train.bin, val.bin   uint16 token streams
    tokenizer.json       the trained tokenizer
    meta.json            { vocab_size, tokenizer }
"""

import argparse
import json
import os

import numpy as np
import requests

from tokenizer import CharTokenizer, BPETokenizer

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
TINY_SHAKESPEARE_URL = (
    "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", choices=["char", "bpe"], default="char")
    ap.add_argument("--vocab_size", type=int, default=1024, help="target vocab for BPE")
    ap.add_argument("--val_frac", type=float, default=0.1)
    ap.add_argument("--input_file", default=None,
                    help="train on this local text file instead of downloading tinyshakespeare")
    args = ap.parse_args()

    os.makedirs(DATA_DIR, exist_ok=True)

    if args.input_file:
        with open(args.input_file, encoding="utf-8") as f:
            text = f.read()
        print(f"corpus: {args.input_file}")
    else:
        input_path = os.path.join(DATA_DIR, "input.txt")
        if not os.path.exists(input_path):
            print("downloading tinyshakespeare...")
            text = requests.get(TINY_SHAKESPEARE_URL, timeout=30).text
            with open(input_path, "w") as f:
                f.write(text)
        else:
            with open(input_path) as f:
                text = f.read()
    print(f"corpus: {len(text):,} characters")

    if args.tokenizer == "char":
        tok = CharTokenizer().train(text)
    else:
        tok = BPETokenizer().train(text, vocab_size=args.vocab_size, verbose=True)
    print(f"tokenizer: {args.tokenizer}, vocab_size={tok.vocab_size}")

    n = len(text)
    split = int(n * (1 - args.val_frac))
    train_ids = tok.encode(text[:split])
    val_ids = tok.encode(text[split:])
    print(f"train tokens: {len(train_ids):,} | val tokens: {len(val_ids):,}")

    assert tok.vocab_size < 65536, "vocab too large for uint16"
    np.array(train_ids, dtype=np.uint16).tofile(os.path.join(DATA_DIR, "train.bin"))
    np.array(val_ids, dtype=np.uint16).tofile(os.path.join(DATA_DIR, "val.bin"))

    tok.save(os.path.join(DATA_DIR, "tokenizer.json"))
    with open(os.path.join(DATA_DIR, "meta.json"), "w") as f:
        json.dump({"vocab_size": tok.vocab_size, "tokenizer": args.tokenizer}, f)
    print(f"wrote train.bin, val.bin, tokenizer.json, meta.json to {DATA_DIR}")


if __name__ == "__main__":
    main()
