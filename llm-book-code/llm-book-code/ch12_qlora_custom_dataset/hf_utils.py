"""Shared helpers: config loading, dtype selection, model/tokenizer loading."""
from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]


def load_config(path: str | os.PathLike) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return cfg


def resolve(path: str | os.PathLike) -> Path:
    """Resolve a path from the config relative to the project root."""
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def set_seed(seed: int) -> None:
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def pick_compute_dtype(name: str = "auto"):
    """bfloat16 on GPUs that support it (A100, L4, RTX 30xx+), float16 otherwise (T4)."""
    import torch

    if name != "auto":
        return getattr(torch, name)
    if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    if torch.cuda.is_available():
        return torch.float16
    return torch.float32  # CPU


def build_bnb_config(qcfg: dict[str, Any]):
    """BitsAndBytes 4-bit (or 8-bit) quantization config. Returns None to load unquantized."""
    import torch
    from transformers import BitsAndBytesConfig

    if not torch.cuda.is_available():
        print("[warn] No CUDA GPU found — bitsandbytes quantization disabled, loading full precision.")
        return None
    if qcfg.get("load_in_4bit"):
        return BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=qcfg.get("bnb_4bit_quant_type", "nf4"),
            bnb_4bit_use_double_quant=qcfg.get("bnb_4bit_use_double_quant", True),
            bnb_4bit_compute_dtype=pick_compute_dtype(qcfg.get("compute_dtype", "auto")),
        )
    if qcfg.get("load_in_8bit"):
        return BitsAndBytesConfig(load_in_8bit=True)
    return None


def load_tokenizer(model_name: str, trust_remote_code: bool = False):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_name, trust_remote_code=trust_remote_code)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def load_model(model_name: str, bnb_config=None, dtype=None, trust_remote_code: bool = False):
    import torch
    from transformers import AutoModelForCausalLM

    kwargs: dict[str, Any] = {"trust_remote_code": trust_remote_code}
    if bnb_config is not None:
        kwargs["quantization_config"] = bnb_config
        kwargs["device_map"] = {"": 0}
    elif torch.cuda.is_available():
        kwargs["device_map"] = {"": 0}
    kwargs["dtype"] = dtype if dtype is not None else pick_compute_dtype("auto")
    return AutoModelForCausalLM.from_pretrained(model_name, **kwargs)


def load_finetuned(cfg: dict[str, Any], adapter_dir: str | None = None, quantized: bool = True):
    """Load base model (4-bit by default) + trained LoRA adapter for inference."""
    from peft import PeftModel

    adapter_dir = adapter_dir or str(resolve(cfg["training"]["output_dir"]))
    mcfg = cfg["model"]
    tok = load_tokenizer(adapter_dir if Path(adapter_dir, "tokenizer_config.json").exists() else mcfg["base_model"],
                         mcfg.get("trust_remote_code", False))
    bnb = build_bnb_config(cfg["quantization"]) if quantized else None
    base = load_model(mcfg["base_model"], bnb, trust_remote_code=mcfg.get("trust_remote_code", False))
    model = PeftModel.from_pretrained(base, adapter_dir)
    model.eval()
    return model, tok


def build_messages(system_prompt: str, user_text: str) -> list[dict[str, str]]:
    msgs = []
    if system_prompt:
        msgs.append({"role": "system", "content": system_prompt})
    msgs.append({"role": "user", "content": user_text})
    return msgs


def generate(model, tok, messages, max_new_tokens: int = 200, temperature: float = 0.0) -> str:
    import torch

    prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tok(prompt, return_tensors="pt").to(model.device)
    gen_kwargs = dict(max_new_tokens=max_new_tokens, pad_token_id=tok.pad_token_id)
    if temperature and temperature > 0:
        gen_kwargs.update(do_sample=True, temperature=temperature, top_p=0.9)
    else:
        gen_kwargs.update(do_sample=False)
    with torch.no_grad():
        out = model.generate(**inputs, **gen_kwargs)
    return tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def read_jsonl(path) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(rows, path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def gpu_memory_gb() -> float:
    import torch

    if not torch.cuda.is_available():
        return 0.0
    return torch.cuda.max_memory_allocated() / 1024**3
