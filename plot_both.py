#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import ast
import json
import os
import re
import string
from typing import List, Sequence, Dict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# ---------- Text normalization & F1 ----------
def _normalize_text(s: str) -> str:
    if s is None:
        return ""
    s = s.strip().lower()
    s = s.translate(str.maketrans("", "", string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _tokens(s: str) -> List[str]:
    s = _normalize_text(s)
    return s.split() if s else []


def f1_score(pred: str, golds: Sequence[str]) -> float:
    pred_toks = _tokens(pred)
    if not golds:
        return 0.0
    best = 0.0
    for g in golds:
        gold_toks = _tokens(g)
        if not pred_toks and not gold_toks:
            best = max(best, 1.0)
            continue
        if not pred_toks or not gold_toks:
            best = max(best, 0.0)
            continue
        common: Dict[str, int] = {}
        for t in pred_toks:
            common[t] = common.get(t, 0) + 1
        overlap = 0
        for t in gold_toks:
            if common.get(t, 0) > 0:
                overlap += 1
                common[t] -= 1
        if overlap == 0:
            f1 = 0.0
        else:
            precision = overlap / len(pred_toks)
            recall = overlap / len(gold_toks)
            f1 = 2 * precision * recall / (precision + recall)
        best = max(best, f1)
    return best


def parse_answers_field(x: str) -> List[str]:
    if x is None:
        return []
    x = str(x).strip()
    try:
        val = json.loads(x)
        if isinstance(val, list):
            return [str(v) for v in val]
        if isinstance(val, str):
            return [val]
    except Exception:
        pass
    try:
        val = ast.literal_eval(x)
        if isinstance(val, list):
            return [str(v) for v in val]
        if isinstance(val, str):
            return [val]
    except Exception:
        pass
    m = re.fullmatch(r"\[\s*(.*?)\s*\]", x)
    if m:
        inner = m.group(1)
        if "," in inner:
            return [p.strip() for p in inner.split(",") if p.strip()]
        return [inner.strip()]
    return [x]


# ---------- Plot helpers ----------
def add_small_jitter(arr: np.ndarray, scale: float = 5e-3) -> np.ndarray:
    if arr.size == 0:
        return arr
    finite = arr[np.isfinite(arr)]
    iqr = np.percentile(finite, 75) - np.percentile(finite, 25) if finite.size >= 2 else 0.0
    jitter_scale = (iqr if iqr > 0 else 1.0) * scale
    rng = np.random.default_rng(42)
    return arr + rng.normal(0.0, jitter_scale, size=arr.shape)


def scatter_one(x, y, x_name, y_name, out_path, title_prefix=None):
    plt.figure(figsize=(7.5, 6.0), dpi=160)
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    xj = add_small_jitter(x)
    yj = add_small_jitter(y)
    plt.scatter(xj, yj, alpha=0.7, s=24)
    plt.axvline(0.0, linestyle="--", linewidth=1)
    plt.axhline(0.0, linestyle="--", linewidth=1)
    if len(xj) >= 2 and np.std(xj) > 0 and np.std(yj) > 0:
        r = float(np.corrcoef(xj, yj)[0, 1])
        corr_text = f"r = {r:.3f}"
    else:
        corr_text = "r = n/a"
    title = f"{title_prefix+' — ' if title_prefix else ''}{y_name} vs {x_name}\n{corr_text}"
    plt.title(title)
    plt.xlabel(x_name)
    plt.ylabel(y_name)
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def grid_3x3(df, y_cols, x_cols, out_pdf, title):
    plt.figure(figsize=(12, 10), dpi=160)
    idx = 1
    for y_key, y_label in y_cols:
        for x_key, x_label in x_cols:
            ax = plt.subplot(3, 3, idx)
            x = df[x_key].to_numpy(dtype=float)
            y = df[y_key].to_numpy(dtype=float)
            xj = add_small_jitter(x)
            yj = add_small_jitter(y)
            ax.scatter(xj, yj, alpha=0.7, s=14)
            ax.axvline(0.0, linestyle="--", linewidth=1)
            ax.axhline(0.0, linestyle="--", linewidth=1)
            ax.set_xlabel(x_label, fontsize=9)
            ax.set_ylabel(y_label, fontsize=9)
            ax.set_title(f"{y_label} vs {x_label}", fontsize=10)
            idx += 1
    plt.suptitle(title)
    plt.tight_layout(rect=[0, 0.02, 1, 0.96])
    plt.savefig(out_pdf)
    plt.close()


# ---------- Main ----------
def main():
    ap = argparse.ArgumentParser(description="9 diff metrics: diff, ratio−1 (no eps), symmetric relative (signed)")
    ap.add_argument("--result-csv", required=True)
    ap.add_argument("--absolute-csv", required=True)
    ap.add_argument("--out-dir", default="diff_9_noeps")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    df_res = pd.read_csv(args.result_csv)
    df_abs = pd.read_csv(args.absolute_csv)
    if "row_idx" not in df_res.columns:
        df_res = df_res.reset_index().rename(columns={"index": "row_idx"})
    if "row_idx" not in df_abs.columns:
        df_abs = df_abs.reset_index().rename(columns={"index": "row_idx"})
    if "answers" not in df_abs.columns:
        raise ValueError("absolute.csv 必须包含 'answers' 列")

    df_abs["answers_list"] = df_abs["answers"].apply(parse_answers_field)
    df = pd.merge(df_res, df_abs[["row_idx", "answers_list"]], on="row_idx", how="inner")

    # Compute F1
    df["f1_uncompressed"] = [
        f1_score(p, refs) for p, refs in zip(df["uncompressed_answer"].fillna(""), df["answers_list"])
    ]
    df["f1_compressed"] = [
        f1_score(p, refs) for p, refs in zip(df["compressed_answer"].fillna(""), df["answers_list"])
    ]

    fu = df["f1_uncompressed"].astype(float)
    fc = df["f1_compressed"].astype(float)
    pu = df["avg_ppl_uncompressed"].astype(float)
    pc = df["avg_ppl_compressed"].astype(float)

    # -------- Difference metrics --------
    # F1
    df["f1_diff"] = fc - fu
    df["f1_ratio_m1"] = fc / fu - 1          # no eps!
    df["f1_rel_sym"] = 2 * (fc - fu) / (fc + fu)

    # PPL
    df["ppl_diff"] = pc - pu
    df["ppl_ratio_m1"] = pc / pu - 1         # no eps!
    df["ppl_rel_sym"] = 2 * (pc - pu) / (pc + pu)

    # Save metrics
    out_csv = os.path.join(args.out_dir, "metrics_noeps.csv")
    df.to_csv(out_csv, index=False)
    print(f"Saved metrics to: {out_csv}")

    # Labels
    y_cols = [
        ("f1_diff", "ΔF1 (c−u)"),
        ("f1_ratio_m1", "F1 ratio−1 (c/u−1)"),
        ("f1_rel_sym", "Symmetric ΔF1 (2(c−u)/(c+u))"),
    ]
    x_cols = [
        ("ppl_diff", "ΔPPL (c−u)"),
        ("ppl_ratio_m1", "PPL ratio−1 (c/u−1)"),
        ("ppl_rel_sym", "Symmetric ΔPPL (2(c−u)/(c+u))"),
    ]

    # Individual plots
    for y_key, y_label in y_cols:
        for x_key, x_label in x_cols:
            out_png = os.path.join(args.out_dir, f"scatter_{y_key}_vs_{x_key}.png")
            scatter_one(df[x_key], df[y_key], x_label, y_label, out_png, title_prefix="Compressed vs Uncompressed")
            print(f"Saved {out_png}")

    # Grid summary
    out_pdf = os.path.join(args.out_dir, "grid_3x3_noeps.pdf")
    grid_3x3(df, y_cols, x_cols, out_pdf, title="9 Signed Diff Metrics (No eps in ratio−1)")
    print(f"Saved: {out_pdf}")
    print("Done.")


if __name__ == "__main__":
    main()
