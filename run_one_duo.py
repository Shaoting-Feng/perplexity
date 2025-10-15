#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
Minimal: send ONE kv-press request with DuoAttentionPress (dummy context),
and print answer + shapes of decode logits and context prefill logits.
"""

from __future__ import annotations
import argparse
from transformers import pipeline
from kvpress import DuoAttentionPress


def main():
    parser = argparse.ArgumentParser(description="Minimal kv-press single request")
    parser.add_argument("--model", type=str, default="meta-llama/Meta-Llama-3.1-8B-Instruct")
    parser.add_argument("--device", type=int, default=0, help="CUDA index, e.g., 0 -> cuda:0")
    parser.add_argument("--compression-rate", type=float, default=0.5,
                        help="head_compression_ratio for DuoAttentionPress")
    parser.add_argument("--rate-csv", type=str, required=True,
                        help="Path to kv-press rates file (csv)")
    parser.add_argument("--prompt", type=str,
                        default="Hi " * 2000)
    args = parser.parse_args()

    # 1) Build press
    press = DuoAttentionPress(
        head_compression_ratio=args.compression_rate,
        csv_file=args.rate_csv,
    )

    # 2) Build pipeline (kv-press-text-generation)
    # Use dtype to avoid deprecation warning
    pipe = pipeline(
        "kv-press-text-generation",
        model=args.model,
        device=f"cuda:{args.device}",
        dtype="bfloat16",
    )

    # 3) Single request with dummy prompt
    out = pipe(args.prompt, press=press)
    print(f"out: { {k: (v.shape if hasattr(v, 'shape') else v) for k, v in out.items()} }")
    print(out.get("answer", ""))

    # Pretty print shapes
    if "logits" in out:
        print("decode logits shape:", tuple(out["logits"].shape))
    else:
        print("decode logits: <missing>")

    if "context_logits" in out and out["context_logits"] is not None:
        print("context prefill logits shape:", tuple(out["context_logits"].shape))
        # context prefill steps should be (len(context_tokens) - 1) after chat templating/truncation
    else:
        print("context prefill logits: <missing or None>")

if __name__ == "__main__":
    main()
