"""Merge the LoRA adapter into the base model and export it for deployment.

    python src/merge_and_export.py --config ch12_qlora_custom_dataset/configs/qwen2.5-3b_8gb.yaml
    python src/merge_and_export.py --config ch12_qlora_custom_dataset/configs/qwen2.5-3b_8gb.yaml --push_to_hub yourname/novamart-bot

Why merge?  A 4-bit base + adapter is great for training, but for serving you
usually want one standalone model. We reload the base in BF16 (NOT 4-bit — merging
into quantized weights loses precision), fold the LoRA weights in, and save.

Next step for laptops/phones: convert the merged model to GGUF and quantize it
for llama.cpp / Ollama / LM Studio (see README, "Deploy with Ollama").
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ch12_qlora_custom_dataset"))

import torch
from peft import PeftModel

from hf_utils import load_config, load_tokenizer, resolve


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--adapter", help="adapter dir (default: training.output_dir)")
    ap.add_argument("--out", help="output dir (default: export.merged_dir)")
    ap.add_argument("--push_to_hub", help="optional Hugging Face repo id, e.g. user/my-model")
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"],
                    help="cpu (default) uses system RAM — a 7B model needs ~16 GB RAM; cuda is faster if it fits")
    args = ap.parse_args()

    cfg = load_config(args.config)
    adapter = str(resolve(args.adapter or cfg["training"]["output_dir"]))
    out = resolve(args.out or cfg["export"]["merged_dir"])
    base_name = cfg["model"]["base_model"]

    from transformers import AutoModelForCausalLM
    dtype = torch.bfloat16 if args.device == "cpu" or torch.cuda.is_bf16_supported() else torch.float16
    print(f"Loading {base_name} in {dtype} on {args.device} ...")
    base = AutoModelForCausalLM.from_pretrained(
        base_name, dtype=dtype, device_map={"": 0} if args.device == "cuda" else "cpu",
        trust_remote_code=cfg["model"].get("trust_remote_code", False))
    model = PeftModel.from_pretrained(base, adapter)
    print("Merging adapter into base weights ...")
    model = model.merge_and_unload()

    tok = load_tokenizer(adapter)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out), safe_serialization=True)
    tok.save_pretrained(str(out))
    size = sum(f.stat().st_size for f in out.glob("*.safetensors")) / 1024**3
    print(f"Merged model saved to {out}  ({size:.2f} GB)")

    if args.push_to_hub:
        model.push_to_hub(args.push_to_hub, private=True)
        tok.push_to_hub(args.push_to_hub, private=True)
        print(f"Pushed to https://huggingface.co/{args.push_to_hub} (private)")


if __name__ == "__main__":
    main()
