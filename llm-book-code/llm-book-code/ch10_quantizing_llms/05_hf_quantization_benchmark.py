"""Chapter 10.6 — Real LLMs: FP16 vs INT8 (LLM.int8) vs FP4 vs NF4 with bitsandbytes on YOUR GPU.

Measures weight memory, perplexity on a Shakespeare excerpt, and generation speed.

  python ch10_quantizing_llms/05_hf_quantization_benchmark.py --model Qwen/Qwen2.5-1.5B-Instruct
  python ch10_quantizing_llms/05_hf_quantization_benchmark.py --model Qwen/Qwen2.5-7B-Instruct --skip_fp16
    (7B in FP16 needs ~15 GB — skip it on an 8-12 GB card)

Needs an NVIDIA GPU. First run downloads the model (~3 GB for 1.5B, ~15 GB for 7B).
"""
import argparse
import gc
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from llmbook.utils import load_shakespeare

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
ap.add_argument("--skip_fp16", action="store_true")
ap.add_argument("--ppl_tokens", type=int, default=8192)
args = ap.parse_args()

if not torch.cuda.is_available():
    sys.exit("This benchmark needs an NVIDIA GPU with CUDA.")

dt = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
VARIANTS = {
    "FP16/BF16": None,
    "INT8 (LLM.int8)": BitsAndBytesConfig(load_in_8bit=True),
    "4-bit FP4": BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="fp4", bnb_4bit_compute_dtype=dt),
    "4-bit NF4": BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=dt),
    "4-bit NF4 + DQ": BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                         bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dt),
}
if args.skip_fp16:
    VARIANTS.pop("FP16/BF16")

tok = AutoTokenizer.from_pretrained(args.model)
text = load_shakespeare()[-200_000:]
ids = tok(text, return_tensors="pt").input_ids[:, :args.ppl_tokens]


@torch.no_grad()
def perplexity(model, window=1024):
    nll, n = 0.0, 0
    for i in range(0, ids.shape[1] - 1, window):
        x = ids[:, i:i + window].cuda()
        if x.shape[1] < 2:
            break
        loss = model(x, labels=x).loss
        nll += loss.item() * (x.shape[1] - 1)
        n += x.shape[1] - 1
    return math.exp(nll / n)


@torch.no_grad()
def speed(model, new=128):
    x = tok("Once upon a time", return_tensors="pt").to("cuda")
    model.generate(**x, max_new_tokens=8, do_sample=False)            # warm-up
    torch.cuda.synchronize(); t = time.time()
    out = model.generate(**x, max_new_tokens=new, min_new_tokens=new, do_sample=False)
    torch.cuda.synchronize()
    return (out.shape[1] - x.input_ids.shape[1]) / (time.time() - t)


rows = []
for name, q in VARIANTS.items():
    print(f"\nLoading {args.model} as {name} ...")
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    m = AutoModelForCausalLM.from_pretrained(args.model, quantization_config=q, dtype=dt, device_map={"": 0})
    m.eval()
    r = dict(variant=name, weights_gb=m.get_memory_footprint() / 1024**3, ppl=perplexity(m),
             tok_s=speed(m), peak_gb=torch.cuda.max_memory_allocated() / 1024**3)
    rows.append(r)
    print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
    del m; gc.collect(); torch.cuda.empty_cache()

print(f"\n{'variant':18s} {'weights GB':>10s} {'peak GB':>8s} {'perplexity':>11s} {'tokens/s':>9s}")
for r in rows:
    print(f"{r['variant']:18s} {r['weights_gb']:10.2f} {r['peak_gb']:8.2f} {r['ppl']:11.3f} {r['tok_s']:9.1f}")
print("\nNote: bitsandbytes 4-bit is optimized for MEMORY, not speed; for fast local inference use GGUF (Ch. 13).")
