#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Fast prefill metrics for Llama-3.1-8B-Instruct (no compression).
Computes in a single forward pass:
  1) Full-sequence prefill PPL (avg over T-1 positions)
  2) Last-token prefill PPL (boundary token)
  3) Token-wise NLL trace + plot (tokenwise_nll.png)

Requires: pip install transformers torch accelerate matplotlib
Optional (faster): pip install flash-attn --no-build-isolation
"""

import math
import argparse
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_NAME = "meta-llama/Meta-Llama-3.1-8B-Instruct"


def compute_prefill_metrics_singlepass(model, tokenizer, text: str, plot_path="tokenwise_nll.png"):
    """
    Single forward pass to get:
      - avg NLL (outs.loss) -> full-sequence PPL
      - token-wise NLLs via logits shift/gather
      - last-token PPL = exp(NLL at final scored position)
    Saves a line plot to `plot_path`.
    """
    model.eval()

    enc = tokenizer(
        text,
        return_tensors="pt",
        truncation=False,
        add_special_tokens=True,
    )
    input_ids = enc["input_ids"].to(model.device)

    # print(f"input_ids[:]:{input_ids[:].tolist()}")
    # print(f"input_ids[-9:]:{input_ids[0, -9:].tolist()}")
    # print(f"input_ids.shape: {input_ids.shape}")
    attention_mask = enc.get("attention_mask", None)
    if attention_mask is not None:
        attention_mask = attention_mask.to(model.device)

    T = input_ids.shape[1]
    if T < 2:
        raise ValueError("Sequence too short (<2 tokens) to compute prefill metrics.")

    with torch.no_grad():
        # One forward with labels: returns both loss (mean NLL) and logits
        outs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=input_ids,     # teacher forcing over the whole sequence
            use_cache=False,
        )
        avg_nll = float(outs.loss.item())
        full_ppl = math.exp(avg_nll)

        # # 查看最后一个被预测的 token
        # last_input_id = int(input_ids[0, -1])
        # last_token_str = tokenizer.decode([last_input_id])
        # print(f"Last input token id: {last_input_id}")
        # print(f"Last input token text: {repr(last_token_str)}")
        # # 对最后一个 token 的预测概率
        # last_logits = outs.logits[:, -2, :]  # 模型用倒数第二个位置预测最后一个token
        # log_probs = torch.log_softmax(last_logits, dim=-1)
        # nll_last = -log_probs[0, last_input_id].item()
        # print(f"NLL of last input token: {nll_last:.4f} (=> PPL={math.exp(nll_last):.2f})")

        # Token-wise NLLs by shifting logits/targets
        # logits: [1, T, V] -> predict positions 0..T-2 against targets 1..T-1
        logits = outs.logits
        # print(f"logits shape: {logits.shape}")
        logits_shifted = logits[:, :-1, :]          # [1, T-1, V]
        targets = input_ids[:, 1:]                  # [1, T-1]

        # Option A: F.cross_entropy (vectorized), reduction='none'
        nlls = F.cross_entropy(
            logits_shifted.reshape(-1, logits_shifted.size(-1)),
            targets.reshape(-1),
            reduction="none"
        ).view(1, -1)                               # [1, T-1]

        # If you prefer manual log_softmax + gather, uncomment:
        # log_probs = torch.log_softmax(logits_shifted, dim=-1)
        # nlls = -log_probs.gather(2, targets.unsqueeze(-1)).squeeze(-1)  # [1, T-1]

        nlls_np = nlls.squeeze(0).float().cpu().numpy()   # (T-1,)
        last_token_ppl = math.exp(float(nlls_np[-1]))
        nll_mean_from_trace = float(nlls_np.mean())

    # Plot (downsample if extremely long)
    downsample = 1
    if nlls_np.size > 20000:
        downsample = max(1, nlls_np.size // 20000)
    x = np.arange(1, nlls_np.size + 1)
    if downsample > 1:
        x_plot = x[::downsample]
        y_plot = nlls_np[::downsample]
    else:
        x_plot, y_plot = x, nlls_np

    plt.figure(figsize=(10, 4))
    plt.plot(x_plot, y_plot)
    plt.xlabel("Token position (predicted; aligns with input_ids[:, 1:])")
    plt.ylabel("NLL (nats)")
    plt.title("Token-wise Negative Log-Likelihood (Prefill)")
    plt.tight_layout()
    plt.savefig(plot_path, dpi=150)
    plt.close()

    return {
        "seq_len": T,
        "effective_tokens": T - 1,
        "avg_nll": avg_nll,
        "full_ppl": full_ppl,
        "nll_mean_from_trace": nll_mean_from_trace,
        "last_token_ppl": last_token_ppl,
        "input_ids": input_ids,  # for optional generation
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=MODEL_NAME, help="HF model id or path")
    parser.add_argument("--no-generate", action="store_true", help="skip the optional generation at the end")
    parser.add_argument("--out-plot", default="tokenwise_nll.png", help="output path for the NLL plot")
    args = parser.parse_args()

    # Load tokenizer & model
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=torch.bfloat16,      # use torch.float16 if your GPU doesn't support bf16
        device_map="auto",
        low_cpu_mem_usage=True,
    )

    # tok = tokenizer.decode([2028])
    # print("Token 2028 ->", repr(tok))

    # Build a long context (replace with your real long text)
    context = "This is a long context. " * 10
    # prompt = f"{context}\n\nQuestion: Summarize the key ideas."
    prompt = f"{context}"

    stats = compute_prefill_metrics_singlepass(model, tokenizer, prompt, plot_path=args.out_plot)

    print(
        f"[Prefill PPL | Uncompressed] "
        f"PPL={stats['full_ppl']:.6f}  "
        f"(avg NLL={stats['avg_nll']:.6f}, seq_len={stats['seq_len']}, "
        f"effective_tokens={stats['effective_tokens']})"
    )
    print(f"[Token-wise NLL] mean={stats['nll_mean_from_trace']:.6f} (≈ avg NLL above)")
    print(f"[Last-token Prefill PPL] {stats['last_token_ppl']:.6f}")
    print(f"Saved token-wise NLL plot to {args.out_plot}")

    if not args.no_generate:
        # Optional deterministic generation to inspect continuation
        inputs = {"input_ids": stats["input_ids"].to(model.device)}
        with torch.inference_mode():
            outputs = model.generate(
                **inputs,
                max_new_tokens=128,
                do_sample=False,   # deterministic (greedy)
                # num_beams=1,
                # eos_token_id=tokenizer.eos_token_id,
                # pad_token_id=tokenizer.eos_token_id,
            )
        generated = outputs[0][stats["input_ids"].shape[-1]:]
        print("\n=== Generated continuation ===\n")
        print(tokenizer.decode(generated, skip_special_tokens=True))


if __name__ == "__main__":
    main()
