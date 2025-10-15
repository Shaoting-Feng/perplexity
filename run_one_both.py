#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# SPDX-License-Identifier: Apache-2.0
"""
Compare perplexity metrics on CSV contexts using the KV-Press pipeline:
- Uncompressed (press=None)
- Compressed (DuoAttentionPress)  — prefill logits reflect compressed KV (your pipeline.py)

Per-entry metrics:
- Average PPL over tokens 2..N (exp(mean NLL))
- Last-token PPL
- PPL distribution (quantiles over per-token PPL)

Notes:
- Reads ONLY the `context` column from the CSV.
- Your modified pipeline.py prepends only BOS and does NOT apply chat templates.
- We compute PPL from `context_logits` returned by the pipeline.
"""

from __future__ import annotations
import argparse
import csv
import math
from typing import Iterable, Tuple, Dict, Any, Optional

import torch
import torch.nn.functional as F
from transformers import pipeline
from kvpress import DuoAttentionPress

# Allow very large fields (long contexts)
csv.field_size_limit(10**9)


def iter_contexts_from_csv(path: str, num_entries: int) -> Iterable[Tuple[int, str]]:
    """
    Yield up to `num_entries` (row_index_in_file, context_text).
    Skips rows with missing/empty `context`.
    """
    count = 0
    with open(path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if "context" not in reader.fieldnames:
            raise RuntimeError("Input CSV must contain a 'context' column.")
        for row_idx, row in enumerate(reader):
            ctx = (row.get("context") or "").strip()
            if not ctx:
                continue
            yield row_idx, ctx
            count += 1
            if count >= num_entries:
                break


def add_bos_only(tokenizer, text: str) -> str:
    bos = getattr(tokenizer, "bos_token", "") or ""
    return bos + text


def compute_ppl_from_context_logits(
    context_logits: torch.Tensor,  # [L-1, V]
    input_ids: torch.Tensor,       # [1, L]
) -> Dict[str, Any]:
    """
    Compute PPL metrics from context logits (predicting tokens 2..L).
    """
    # Align shapes to next-token prediction
    # logits for positions 0..L-2 (already context_logits) predict labels 1..L-1
    shift_logits = context_logits.unsqueeze(0).to(torch.float32)  # [1, L-1, V]
    shift_labels = input_ids[:, 1:].contiguous()                  # [1, L-1]
    vocab = shift_logits.size(-1)

    ce = F.cross_entropy(
        shift_logits.view(-1, vocab),
        shift_labels.view(-1),
        reduction="none",
    ).view(1, -1)[0]  # [L-1], float32

    ppl = torch.exp(ce)  # [L-1], float32
    avg_ppl = math.exp(float(ce.mean().item()))
    last_token_ppl = float(ppl[-1].item())

    # Quantiles
    qs = [0.0, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 1.0]
    qs_t = torch.tensor(qs, dtype=torch.float32, device=ppl.device)
    quantiles = torch.quantile(ppl, qs_t).cpu().tolist()

    return {
        "avg_ppl": avg_ppl,
        "last_token_ppl": last_token_ppl,
        "ppl_quantiles": {str(q): v for q, v in zip(qs, quantiles)},
    }


def print_report(title: str, metrics: Dict[str, Any], seq_len: int):
    print(f"\n===== {title} =====")
    print(f"sequence length (tokens): {seq_len}")
    print(f"Average PPL      : {metrics['avg_ppl']:.6f}")
    print(f"Last-token PPL   : {metrics['last_token_ppl']:.6f}")
    print("PPL quantiles:")
    for q, v in metrics["ppl_quantiles"].items():
        print(f"  q={q:>4}: {v:.6f}")


def main():
    ap = argparse.ArgumentParser(description="Compare PPL on CSV contexts using KV-Press pipeline")
    ap.add_argument("--model", type=str, default="meta-llama/Meta-Llama-3.1-8B-Instruct")
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--dtype", type=str, default="bfloat16", choices=["float16", "bfloat16", "float32"])
    ap.add_argument("--max-context-length", type=int, default=None, help="Optional truncate tokenized context")

    # CSV inputs
    ap.add_argument("--input-csv", type=str, required=True, help="CSV file containing a 'context' column")
    ap.add_argument("--num-entries", type=int, required=True, help="Number of contexts to evaluate")

    # Compression
    ap.add_argument("--rate-csv", type=str, required=True, help="CSV for DuoAttentionPress (rates)")
    ap.add_argument("--compression-rate", type=float, default=0.5, help="head_compression_ratio")
    args = ap.parse_args()

    # Build pipeline (uses your modified KVPressTextGenerationPipeline)
    dtype_map = {"float16": "float16", "bfloat16": "bfloat16", "float32": "float32"}
    pipe = pipeline(
        "kv-press-text-generation",
        model=args.model,
        device=args.device,   # e.g., "cuda:0"
        dtype=dtype_map[args.dtype],
    )

    tok = pipe.tokenizer  # use same tokenizer as the pipeline

    for row_idx, raw_context in iter_contexts_from_csv(args.input_csv, args.num_entries):
        raw_context = "Hi " * 2000

        # Build the exact context string expected by your pipeline (BOS-only)
        context_text = add_bos_only(tok, raw_context)

        # Tokenize here to know L for reporting and alignment
        input_ids = tok.encode(context_text, return_tensors="pt", add_special_tokens=False)

        if args.max_context_length is not None and input_ids.shape[1] > args.max_context_length:
            input_ids = input_ids[:, : args.max_context_length]
            # Also truncate the text-based call so the pipeline sees the same content:
            # Re-decode to text to keep exact match (optional but safest)
            context_text = tok.decode(input_ids[0], skip_special_tokens=False)

        seq_len = input_ids.shape[1]
        print("\n" + "=" * 80)
        print(f"Row #{row_idx} | Tokenized length: {seq_len}")

        # ---------- UNCOMPRESSED (no press) ----------
        out_u = pipe(context_text, press=None)
        ctx_logits_u = out_u.get("context_logits", None)
        if ctx_logits_u is None:
            raise RuntimeError("Pipeline did not return 'context_logits' for uncompressed run.")
        # Ensure tensor type
        if not isinstance(ctx_logits_u, torch.Tensor):
            ctx_logits_u = torch.tensor(ctx_logits_u)
        metrics_uncomp = compute_ppl_from_context_logits(ctx_logits_u, input_ids)
        print_report("UNCOMPRESSED (baseline)", metrics_uncomp, seq_len)

        # ---------- COMPRESSED (fresh DuoAttentionPress) ----------
        press = DuoAttentionPress(
            head_compression_ratio=args.compression_rate,
            csv_file=args.rate_csv,
        )
        out_c = pipe(context_text, press=press)
        ctx_logits_c = out_c.get("context_logits", None)
        if ctx_logits_c is None:
            raise RuntimeError("Pipeline did not return 'context_logits' for compressed run.")
        if not isinstance(ctx_logits_c, torch.Tensor):
            ctx_logits_c = torch.tensor(ctx_logits_c)
        metrics_comp = compute_ppl_from_context_logits(ctx_logits_c, input_ids)
        print_report("COMPRESSED (DuoAttentionPress prefill)", metrics_comp, seq_len)

        # No cross-row summary, no answers printed.


if __name__ == "__main__":
    main()
