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

Plus: writes a summary CSV (--output-csv, default: "output-csv").
"""

from __future__ import annotations
import argparse
import csv
import math
from typing import Iterable, Tuple, Dict, Any, Optional

import torch
import torch.nn.functional as F
from transformers import pipeline
from kvpress import StreamingLLMPress

# Allow very large fields (long contexts)
csv.field_size_limit(10**9)


def iter_contexts_from_csv(path: str, num_entries: Optional[int]) -> Iterable[Tuple[int, str, str]]:
    """
    Yield up to `num_entries` (row_index_in_file, context_text, question_text).
    If num_entries is None, iterate all rows.
    Skips rows with missing/empty `context`.
    """
    count = 0
    with open(path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or "context" not in reader.fieldnames:
            raise RuntimeError("Input CSV must contain a 'context' column.")
        for row_idx, row in enumerate(reader):
            ctx = (row.get("context") or "").strip()
            question = (row.get("input") or "").strip()
            question = (
                'Provide the correct answer in no more than five words. '
                'Do not include any heading or the word "Answer:"—respond with the answer text only. '
                f"Question: {question}"
            )
            if not ctx:
                continue
            yield row_idx, ctx, question
            count += 1
            if num_entries is not None and count >= num_entries:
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
    ap.add_argument("--num-entries", type=int, default=None, help="Number of contexts to evaluate (default: all)")
    ap.add_argument("--output-csv", type=str, default="output-csv",
                    help="Path to output CSV file (default: output-csv)")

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

    # === open summary CSV for writing results ===
    with open(args.output_csv, "w", encoding="utf-8", newline="") as csv_out:
        writer = csv.DictWriter(
            csv_out,
            fieldnames=[
                "row_idx",
                "sequence_length",
                "avg_ppl_uncompressed",
                "avg_ppl_compressed",
                "uncompressed_answer",
                "compressed_answer",
            ],
        )
        writer.writeheader()

        for row_idx, raw_context, raw_question in iter_contexts_from_csv(args.input_csv, args.num_entries):
            context_text = raw_context

            print("\n" + "=" * 80)
            print(f"Row #{row_idx}")

            # ---------- UNCOMPRESSED (no press) ----------
            out_u = pipe(context_text, press=None, question=raw_question)
            ans_u = out_u.get("answer", "")
            print(f"Uncompressed answer: {ans_u}\n")

            # ---------- COMPRESSED (fresh DuoAttentionPress) ----------
            # press = DuoAttentionPress(
            #     head_compression_ratio=args.compression_rate,
            #     csv_file=args.rate_csv,
            # )
            press = StreamingLLMPress(compression_ratio=args.compression_rate)
            out_c = pipe(context_text, press=press, question=raw_question)
            ans_c = out_c.get("answer", "")
            print(f"Compressed answer: {ans_c}\n")

            # Use shapes from compressed run for consistency
            input_ids = out_c.get("context_ids", None)
            if not isinstance(input_ids, torch.Tensor):
                input_ids = torch.tensor(input_ids)
            seq_len = int(input_ids.shape[1])

            # Fetch logits (uncompressed + compressed)
            ctx_logits_u = out_c.get("context_logits", None)
            ctx_logits_c = out_c.get("compressed_context_logits", None)
            if not isinstance(ctx_logits_u, torch.Tensor):
                ctx_logits_u = torch.tensor(ctx_logits_u)
            if not isinstance(ctx_logits_c, torch.Tensor):
                ctx_logits_c = torch.tensor(ctx_logits_c)

            metrics_uncomp = compute_ppl_from_context_logits(ctx_logits_u, input_ids)
            print_report("UNCOMPRESSED (baseline)", metrics_uncomp, seq_len)

            metrics_comp = compute_ppl_from_context_logits(ctx_logits_c, input_ids)
            print_report("COMPRESSED (DuoAttentionPress prefill)", metrics_comp, seq_len)

            # === write a single row to output CSV ===
            writer.writerow(
                {
                    "row_idx": row_idx,
                    "sequence_length": seq_len,
                    "avg_ppl_uncompressed": f"{metrics_uncomp['avg_ppl']:.6f}",
                    "avg_ppl_compressed": f"{metrics_comp['avg_ppl']:.6f}",
                    "uncompressed_answer": ans_u,
                    "compressed_answer": ans_c,
                }
            )


if __name__ == "__main__":
    main()
