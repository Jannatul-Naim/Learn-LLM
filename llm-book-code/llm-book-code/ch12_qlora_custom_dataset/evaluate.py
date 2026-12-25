"""Compare the base model vs. your fine-tuned model on the held-out test set.

    python ch12_qlora_custom_dataset/evaluate.py --config ch12_qlora_custom_dataset/configs/qwen2.5-3b_8gb.yaml

Loads the 4-bit base model ONCE, attaches the LoRA adapter, and generates every
answer twice: with the adapter disabled (= base model) and enabled (= fine-tuned).
Writes:
  outputs/eval/comparison.csv   side-by-side answers for manual review
  outputs/eval/metrics.json     ROUGE-L, token F1, exact match, latency
"""
from __future__ import annotations

import argparse
import json
import re
import time
from collections import Counter

import pandas as pd

from hf_utils import generate, load_config, load_finetuned, read_jsonl, resolve, set_seed


def normalize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def lcs_len(a: list[str], b: list[str]) -> int:
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b):
            cur.append(prev[j] + 1 if x == y else max(prev[j + 1], cur[j]))
        prev = cur
    return prev[-1]


def rouge_l(pred: str, ref: str) -> float:
    p, r = normalize(pred), normalize(ref)
    if not p or not r:
        return 0.0
    lcs = lcs_len(p, r)
    if lcs == 0:
        return 0.0
    prec, rec = lcs / len(p), lcs / len(r)
    return 2 * prec * rec / (prec + rec)


def token_f1(pred: str, ref: str) -> float:
    p, r = normalize(pred), normalize(ref)
    common = sum((Counter(p) & Counter(r)).values())
    if common == 0:
        return 0.0
    prec, rec = common / len(p), common / len(r)
    return 2 * prec * rec / (prec + rec)


def score(preds, refs, latencies):
    n = len(refs)
    return {
        "rougeL_f1": round(sum(rouge_l(p, r) for p, r in zip(preds, refs)) / n, 4),
        "token_f1": round(sum(token_f1(p, r) for p, r in zip(preds, refs)) / n, 4),
        "exact_match": round(sum(normalize(p) == normalize(r) for p, r in zip(preds, refs)) / n, 4),
        "avg_answer_words": round(sum(len(p.split()) for p in preds) / n, 1),
        "avg_latency_s": round(sum(latencies) / n, 3),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--adapter", help="adapter dir (default: training.output_dir)")
    ap.add_argument("--limit", type=int, default=0, help="only evaluate first N test examples")
    args = ap.parse_args()

    cfg = load_config(args.config)
    ecfg = cfg["evaluation"]
    set_seed(cfg["training"].get("seed", 42))

    test = read_jsonl(resolve(cfg["data"]["processed_dir"]) / "test.jsonl")
    if args.limit:
        test = test[: args.limit]

    model, tok = load_finetuned(cfg, args.adapter)
    gen = dict(max_new_tokens=ecfg["max_new_tokens"], temperature=ecfg["temperature"])

    rows, base_preds, ft_preds, base_lat, ft_lat, refs = [], [], [], [], [], []
    for i, ex in enumerate(test, 1):
        ref = ex["completion"][0]["content"]
        t = time.time()
        with model.disable_adapter():
            b = generate(model, tok, ex["prompt"], **gen)
        base_lat.append(time.time() - t)
        t = time.time()
        f = generate(model, tok, ex["prompt"], **gen)
        ft_lat.append(time.time() - t)

        refs.append(ref); base_preds.append(b); ft_preds.append(f)
        rows.append({"question": ex["prompt"][-1]["content"], "reference": ref,
                     "base_model": b, "fine_tuned": f,
                     "base_rougeL": round(rouge_l(b, ref), 3), "ft_rougeL": round(rouge_l(f, ref), 3)})
        print(f"[{i}/{len(test)}] base={rows[-1]['base_rougeL']:.2f}  fine-tuned={rows[-1]['ft_rougeL']:.2f}")

    metrics = {"num_examples": len(test),
               "base_model": score(base_preds, refs, base_lat),
               "fine_tuned": score(ft_preds, refs, ft_lat)}

    out = resolve(ecfg["results_dir"])
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "comparison.csv", index=False)
    with open(out / "metrics.json", "w") as fh:
        json.dump(metrics, fh, indent=2)

    print("\n" + json.dumps(metrics, indent=2))
    print(f"\nSide-by-side answers: {out / 'comparison.csv'}")


if __name__ == "__main__":
    main()
