"""Chapter 14.5 — DPO on a real model with Hugging Face TRL + QLoRA (4-bit base + LoRA).

  1. builds a preference dataset from data/novamart_support.csv
     (chosen = correct answer, rejected = wrong-question answer or rude reply)
  2. trains new LoRA adapters with DPO on a 4-bit base. The frozen REFERENCE model is that
     same base with the adapters switched off — so start from your SFT model:

  python ch14_alignment_dpo/train_dpo_trl.py --model Qwen/Qwen2.5-1.5B-Instruct       # raw instruct model
  python ch14_alignment_dpo/train_dpo_trl.py --model outputs/qwen3b/merged             # your merged SFT model (Ch. 13)

Needs an NVIDIA GPU.
"""
import argparse
import csv
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ch12_qlora_custom_dataset"))

import torch
from datasets import Dataset
from peft import LoraConfig, prepare_model_for_kbit_training
from trl import DPOConfig, DPOTrainer

from hf_utils import build_bnb_config, load_model, load_tokenizer, pick_compute_dtype

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
ap.add_argument("--out", default=str(ROOT / "outputs" / "dpo-adapter"))
ap.add_argument("--beta", type=float, default=0.1)
ap.add_argument("--epochs", type=int, default=2)
args = ap.parse_args()

SYSTEM = ("You are NovaMart's friendly customer support assistant. Answer clearly and briefly "
          "using NovaMart's policies.")
RUDE = ["Figure it out yourself.", "Not my problem.", "Read the website.", "I don't care, ask someone else."]
rows = list(csv.DictReader(open(ROOT / "data" / "novamart_support.csv", encoding="utf-8")))
rng = random.Random(0)
examples = []
for r in rows:
    prompt = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": r["question"]}]
    chosen = [{"role": "assistant", "content": r["answer"]}]
    for rejected_text in [rng.choice([o for o in rows if o is not r])["answer"], rng.choice(RUDE)]:
        examples.append({"prompt": prompt, "chosen": chosen,
                         "rejected": [{"role": "assistant", "content": rejected_text}]})
rng.shuffle(examples)
n_eval = max(8, len(examples) // 10)
ds_eval, ds_train = Dataset.from_list(examples[:n_eval]), Dataset.from_list(examples[n_eval:])
print(f"preference pairs: train {len(ds_train)}, eval {len(ds_eval)}")

tok = load_tokenizer(args.model)
dtype = pick_compute_dtype("auto")
model = load_model(args.model, build_bnb_config({"load_in_4bit": True, "bnb_4bit_quant_type": "nf4",
                                                 "bnb_4bit_use_double_quant": True}), dtype=dtype)
model = prepare_model_for_kbit_training(model)
peft_config = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules="all-linear",
                         task_type="CAUSAL_LM")

cfg = DPOConfig(
    output_dir=args.out,
    beta=args.beta,
    num_train_epochs=args.epochs,
    per_device_train_batch_size=2,
    gradient_accumulation_steps=8,
    learning_rate=5e-5,                # DPO uses a much smaller LR than SFT
    lr_scheduler_type="cosine",
    warmup_steps=0.1,
    max_length=512,
    logging_steps=5,
    eval_strategy="epoch",
    save_strategy="epoch",
    bf16=dtype == torch.bfloat16,
    fp16=dtype == torch.float16,
    activation_checkpointing=True,
    report_to="none",
)
trainer = DPOTrainer(model=model, args=cfg, train_dataset=ds_train, eval_dataset=ds_eval,
                     processing_class=tok, peft_config=peft_config)
trainer.train()
print(trainer.evaluate())       # look at eval_rewards/accuracies and eval_rewards/margins
trainer.save_model(args.out)
print(f"DPO adapter saved to {args.out}")
