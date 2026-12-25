"""QLoRA fine-tuning: 4-bit quantized frozen base model + trainable LoRA adapters.

    python ch12_qlora_custom_dataset/train_qlora.py --config ch12_qlora_custom_dataset/configs/qwen2.5-3b_8gb.yaml

What happens:
  1. The base model is loaded with its weights quantized to 4-bit NF4 (~4x less memory).
  2. Small low-rank adapter matrices (LoRA) are attached to every linear layer.
  3. Only the adapters are trained (usually <1% of parameters); the 4-bit base stays frozen.
  4. The adapter (a few MB to ~100 MB) is saved to training.output_dir.
"""
from __future__ import annotations

import argparse
import json
import time

import torch
from datasets import load_dataset
from peft import LoraConfig, prepare_model_for_kbit_training
from trl import SFTConfig, SFTTrainer

from hf_utils import (build_bnb_config, gpu_memory_gb, load_config, load_model, load_tokenizer,
                   pick_compute_dtype, resolve, set_seed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--max_steps", type=int, default=-1, help="override epochs for a quick run")
    args = ap.parse_args()

    cfg = load_config(args.config)
    mcfg, qcfg, lcfg, tcfg, dcfg = cfg["model"], cfg["quantization"], cfg["lora"], cfg["training"], cfg["data"]
    set_seed(tcfg.get("seed", 42))

    # ---------- Data ----------
    data_dir = resolve(dcfg["processed_dir"])
    ds = load_dataset("json", data_files={"train": str(data_dir / "train.jsonl"),
                                          "validation": str(data_dir / "val.jsonl")})
    print(ds)

    # ---------- Model (4-bit) ----------
    tok = load_tokenizer(mcfg["base_model"], mcfg.get("trust_remote_code", False))
    bnb = build_bnb_config(qcfg)
    compute_dtype = pick_compute_dtype(qcfg.get("compute_dtype", "auto"))
    model = load_model(mcfg["base_model"], bnb, dtype=compute_dtype,
                       trust_remote_code=mcfg.get("trust_remote_code", False))
    model.config.use_cache = False  # required with gradient checkpointing

    if bnb is not None:
        # Casts norms to fp32, enables input grads, turns on gradient checkpointing
        model = prepare_model_for_kbit_training(
            model, use_gradient_checkpointing=tcfg.get("gradient_checkpointing", True),
            activation_checkpointing_kwargs={"use_reentrant": False})
    print(f"Base model memory footprint: {model.get_memory_footprint() / 1024**3:.2f} GB")

    # ---------- LoRA ----------
    peft_config = LoraConfig(
        r=lcfg["r"],
        lora_alpha=lcfg["alpha"],
        lora_dropout=lcfg["dropout"],
        target_modules=lcfg["target_modules"],
        bias="none",
        task_type="CAUSAL_LM",
    )

    # ---------- Training ----------
    use_bf16 = compute_dtype == torch.bfloat16
    use_fp16 = compute_dtype == torch.float16
    sft_args = SFTConfig(
        output_dir=str(resolve(tcfg["output_dir"])),
        num_train_epochs=tcfg["num_train_epochs"],
        max_steps=args.max_steps,
        per_device_train_batch_size=tcfg["per_device_train_batch_size"],
        per_device_eval_batch_size=tcfg["per_device_train_batch_size"],
        gradient_accumulation_steps=tcfg["gradient_accumulation_steps"],
        learning_rate=float(tcfg["learning_rate"]),
        lr_scheduler_type=tcfg["lr_scheduler_type"],
        warmup_steps=tcfg.get("warmup_steps", 0),
        weight_decay=tcfg.get("weight_decay", 0.0),
        max_length=tcfg["max_length"],
        logging_steps=tcfg["logging_steps"],
        eval_strategy=tcfg.get("eval_strategy", "epoch"),
        eval_steps=tcfg["eval_steps"],
        save_strategy=tcfg.get("eval_strategy", "epoch"),   # must match eval for load_best_model_at_end
        save_steps=tcfg["save_steps"],
        save_total_limit=tcfg.get("save_total_limit", 2),
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        activation_checkpointing=tcfg.get("gradient_checkpointing", True),  # a.k.a. gradient checkpointing
        activation_checkpointing_kwargs={"use_reentrant": False},
        optim=tcfg["optim"] if torch.cuda.is_available() else "adamw_torch",
        bf16=use_bf16,
        fp16=use_fp16,
        completion_only_loss=True,   # learn the answers, not the questions
        report_to=tcfg.get("report_to", "none"),
        seed=tcfg.get("seed", 42),
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_args,
        train_dataset=ds["train"],
        eval_dataset=ds["validation"],
        processing_class=tok,
        peft_config=peft_config,
    )
    trainer.model.print_trainable_parameters()

    t0 = time.time()
    train_result = trainer.train()
    minutes = (time.time() - t0) / 60
    eval_metrics = trainer.evaluate()

    out_dir = resolve(tcfg["output_dir"])
    trainer.save_model(str(out_dir))   # saves only the LoRA adapter
    tok.save_pretrained(str(out_dir))

    summary = {
        "base_model": mcfg["base_model"],
        "train_loss": train_result.training_loss,
        "eval_loss": eval_metrics.get("eval_loss"),
        "train_minutes": round(minutes, 2),
        "peak_gpu_memory_gb": round(gpu_memory_gb(), 2),
        "train_examples": len(ds["train"]),
        "lora_r": lcfg["r"],
    }
    with open(out_dir / "training_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))
    print(f"\nAdapter saved to {out_dir}")


if __name__ == "__main__":
    main()
