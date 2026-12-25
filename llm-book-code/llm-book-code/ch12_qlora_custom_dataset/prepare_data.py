"""Turn your raw custom dataset into train/val/test files ready for fine-tuning.

Accepted input formats (.csv, .json, .jsonl):
  1. question / answer                       (simple Q&A)
  2. instruction / input (optional) / output (Alpaca style)
  3. prompt / response
  4. messages = [{"role": ..., "content": ...}, ...]   (chat style, JSON/JSONL only)

Output (data/processed/{train,val,test}.jsonl) uses TRL's conversational
prompt-completion format, so the loss is computed ONLY on the assistant answer:
  {"prompt": [{"role":"system",...},{"role":"user",...}],
   "completion": [{"role":"assistant",...}]}

Usage:
  python ch12_qlora_custom_dataset/prepare_data.py --config ch12_qlora_custom_dataset/configs/qwen2.5-3b_8gb.yaml
  python ch12_qlora_custom_dataset/prepare_data.py --config ch12_qlora_custom_dataset/configs/qwen2.5-3b_8gb.yaml --input my_data.jsonl
"""
from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path

import pandas as pd

from hf_utils import load_config, resolve, write_jsonl

COLUMN_ALIASES = {
    "user": ["question", "instruction", "prompt", "query", "input_text", "user"],
    "context": ["input", "context"],
    "assistant": ["answer", "output", "response", "completion", "assistant", "target"],
}


def clean(text) -> str:
    if text is None or (isinstance(text, float) and pd.isna(text)):
        return ""
    text = str(text).replace("\r\n", "\n").strip()
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text


def load_raw(path: Path) -> list[dict]:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path).to_dict("records")
    if suffix == ".jsonl":
        with open(path, encoding="utf-8") as f:
            return [json.loads(l) for l in f if l.strip()]
    if suffix == ".json":
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, list) else data["data"]
    raise ValueError(f"Unsupported file type: {suffix}")


def find_col(row: dict, kind: str) -> str | None:
    lower = {k.lower().strip(): k for k in row}
    for alias in COLUMN_ALIASES[kind]:
        if alias in lower:
            return lower[alias]
    return None


def to_example(row: dict, system_prompt: str) -> dict | None:
    sys_msg = [{"role": "system", "content": system_prompt}] if system_prompt else []

    # Chat format
    if "messages" in row:
        msgs = [{"role": m["role"], "content": clean(m["content"])} for m in row["messages"]]
        if not msgs or msgs[-1]["role"] != "assistant" or not msgs[-1]["content"]:
            return None
        prompt = msgs[:-1]
        if prompt and prompt[0]["role"] != "system":
            prompt = sys_msg + prompt
        return {"prompt": prompt, "completion": [msgs[-1]]}

    # Column formats
    u_col, c_col, a_col = find_col(row, "user"), find_col(row, "context"), find_col(row, "assistant")
    if u_col is None or a_col is None:
        return None
    user, ctx, ans = clean(row[u_col]), clean(row[c_col]) if c_col else "", clean(row[a_col])
    if not user or not ans:
        return None
    if ctx and c_col != u_col:
        user = f"{user}\n\n{ctx}"
    return {
        "prompt": sys_msg + [{"role": "user", "content": user}],
        "completion": [{"role": "assistant", "content": ans}],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--input", help="override data.raw_file from the config")
    args = ap.parse_args()

    cfg = load_config(args.config)
    dcfg = cfg["data"]
    raw_path = resolve(args.input or dcfg["raw_file"])
    out_dir = resolve(dcfg["processed_dir"])

    rows = load_raw(raw_path)
    examples, skipped = [], 0
    for r in rows:
        ex = to_example(r, dcfg.get("system_prompt", "").strip())
        if ex is None:
            skipped += 1
        else:
            examples.append(ex)

    # Remove exact duplicate questions (keeps first occurrence)
    seen, unique = set(), []
    for ex in examples:
        key = ex["prompt"][-1]["content"].lower()
        if key not in seen:
            seen.add(key)
            unique.append(ex)
    dupes = len(examples) - len(unique)

    random.Random(dcfg.get("seed", 42)).shuffle(unique)
    n = len(unique)
    n_test = max(1, int(n * dcfg.get("test_ratio", 0.1)))
    n_val = max(1, int(n * dcfg.get("val_ratio", 0.1)))
    test, val, train = unique[:n_test], unique[n_test:n_test + n_val], unique[n_test + n_val:]

    write_jsonl(train, out_dir / "train.jsonl")
    write_jsonl(val, out_dir / "val.jsonl")
    write_jsonl(test, out_dir / "test.jsonl")

    ans_words = [len(ex["completion"][0]["content"].split()) for ex in unique]
    print(f"Loaded {len(rows)} rows from {raw_path.name}")
    print(f"  skipped (missing fields): {skipped}   duplicates removed: {dupes}")
    print(f"  train={len(train)}  val={len(val)}  test={len(test)}  -> {out_dir}")
    print(f"  answer length (words): min={min(ans_words)} avg={sum(ans_words)/len(ans_words):.0f} max={max(ans_words)}")
    roles = Counter(m["role"] for ex in unique for m in ex["prompt"])
    print(f"  prompt roles: {dict(roles)}")
    if len(train) < 200:
        print("  [tip] For real results aim for 500-2,000+ high-quality examples.")


if __name__ == "__main__":
    main()
