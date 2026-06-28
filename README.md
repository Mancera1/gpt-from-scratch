# gpt-from-scratch

A GPT language model built from the raw parts in PyTorch: tokenizer, attention,
training loop, the lot. It started as a way to understand every line, and grew
into a single configurable model that can be a faithful GPT-2 or a modern
decoder with the tricks from recent open models.

Out of the box `GPTConfig` is GPT-2 (learned positional embeddings, LayerNorm,
GELU, multi-head attention). Flags swap in the modern pieces, or turn on the
sparse / long-context machinery, without touching the rest of the code.

## What's in it

Tokenizers (no external libraries):
- character level, instant, good for small corpora
- byte-level BPE, the algorithm behind GPT-2's tokenizer

Architecture, all config driven:
- positions: learned embeddings or RoPE (with optional YaRN scaling for long context)
- norm: LayerNorm or RMSNorm
- activation: GELU, ReLU^2, or SwiGLU
- attention: multi-head or grouped-query, run through the fused flash kernel or
  an explicit scaled-dot-product path, with optional QK-norm, learned attention
  sinks, and sliding-window masking on alternating layers
- feed-forward: dense, or a sparse mixture of experts (top-k router, SwiGLU experts)
- weight tying and GPT-2 residual scaling

Also: MXFP4 4-bit weight quantization (`quant.py`), greedy and top-k sampling,
and an optional Muon optimizer (`optim.py`).

## Setup

    python -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt

## Quickstart

    # download + tokenize tinyshakespeare (char level)
    python prepare_data.py

    # train a small GPT-2 on CPU
    python train.py --device cpu --n_layer 4 --n_head 4 --n_embd 128 --max_iters 500

    # sample
    python sample.py --prompt "ROMEO:" --greedy

On a GPU, a fuller run:

    python prepare_data.py --tokenizer bpe --vocab_size 4096
    python train.py --device cuda --compile --max_iters 5000

## Picking an architecture

`train.py` exposes the config as flags. A few examples:

    # GPT-2 (the default)
    python train.py

    # modern decoder: RoPE + RMSNorm + SwiGLU + QK-norm
    python train.py --pos_emb rope --norm rmsnorm --activation swiglu --qk_norm

    # grouped-query attention with sliding window and attention sinks
    python train.py --pos_emb rope --n_kv_head 2 --sliding_window 256 --attention_sinks

    # sparse mixture of experts
    python train.py --moe --n_expert 8 --moe_top_k 2

    # Muon optimizer for the hidden matrices
    python train.py --muon

## Files

    model.py        GPTConfig + the model; forward and generate
    layers.py       norms, activations, dense MLP, sparse MoE
    attention.py    RoPE/YaRN, grouped-query attention, sinks, sliding window
    quant.py        MXFP4 quantize/dequantize
    tokenizer.py    char and byte-level BPE tokenizers
    prepare_data.py download/load a corpus, tokenize, write train/val bins
    train.py        training loop: schedule, grad accumulation, AMP, checkpoints
    optim.py        the optional Muon optimizer
    sample.py       load a checkpoint and generate

## In short

One small, readable codebase that trains a GPT from scratch and can be a classic
GPT-2 or a modern sparse, long-context decoder. The tokenizer, attention,
optimizer, and 4-bit quantization are all implemented by hand, and every
architecture variant is unit-tested with real forward and backward passes.
