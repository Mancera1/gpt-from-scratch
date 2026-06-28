"""
sample.py - generate text from a trained checkpoint.

    python sample.py --prompt "ROMEO:" --max_new_tokens 300
    python sample.py --device cpu --num_samples 3
"""

import argparse
import os

import torch

from model import GPT, GPTConfig, migrate_state_dict
from tokenizer import load_tokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="out")
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--prompt", default="\n")
    ap.add_argument("--num_samples", type=int, default=1)
    ap.add_argument("--max_new_tokens", type=int, default=300)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top_k", type=int, default=200)
    ap.add_argument("--greedy", action="store_true", help="argmax decoding instead of sampling")
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    tok = load_tokenizer(os.path.join(args.data_dir, "tokenizer.json"))

    ckpt = torch.load(os.path.join(args.out_dir, "ckpt.pt"), map_location=args.device, weights_only=False)
    cfg = GPTConfig.from_ckpt(ckpt["config"])
    model = GPT(cfg)
    model.load_state_dict(migrate_state_dict(ckpt["model"]))
    model.to(args.device).eval()

    start_ids = tok.encode(args.prompt) or tok.encode("\n")
    x = torch.tensor(start_ids, dtype=torch.long, device=args.device)[None, ...]

    for s in range(args.num_samples):
        y = model.generate(x, args.max_new_tokens, temperature=args.temperature,
                           top_k=args.top_k, greedy=args.greedy)
        print(f"\n- sample {s + 1} -")
        print(tok.decode(y[0].tolist()))


if __name__ == "__main__":
    main()
