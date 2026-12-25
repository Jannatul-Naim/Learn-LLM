"""Chapter 8.6 — Will it fit on my GPU? Memory estimates for full fine-tuning vs LoRA vs QLoRA.

Rules of thumb (per parameter):
  full FT, mixed precision AdamW: 2 (bf16 weights) + 4 (fp32 master) + 4 (grad) + 8 (Adam m,v) = 18 bytes
  LoRA:  base weights 2 bytes (frozen, bf16) + adapters with the full 18 bytes/param
  QLoRA: base weights ~0.53 bytes (NF4 + double-quant constants) + adapters
Plus activations and the output logits (tokens x vocab!), which depend on batch size, sequence length and gradient checkpointing.

Run:  python ch08_training_deep_dive/memory_calculator.py --gpu_gb 12
"""
import argparse

ap = argparse.ArgumentParser()
ap.add_argument("--gpu_gb", type=float, default=12.0)
ap.add_argument("--seq_len", type=int, default=1024)
ap.add_argument("--batch", type=int, default=2)
args = ap.parse_args()

# name: (total params, d_model, layers, approx LoRA r=16 all-linear trainable params, vocab)
MODELS = {
    "Qwen2.5-0.5B": (0.49e9, 896, 24, 8.8e6, 151936),
    "Qwen2.5-1.5B": (1.54e9, 1536, 28, 18.5e6, 151936),
    "Qwen2.5-3B": (3.09e9, 2048, 36, 29.9e6, 151936),
    "Qwen2.5-7B": (7.61e9, 3584, 28, 40.4e6, 152064),
}
GB = 1024**3


def activations(d, L, ckpt=True):
    """Very rough: with gradient checkpointing keep ~ 2 bytes * d per token per layer (layer inputs)
    + one layer recomputed in full (~34 * d bytes/token). Without: ~34*d bytes/token/layer."""
    tokens = args.seq_len * args.batch
    per_layer = 2 * d if ckpt else 34 * d
    return tokens * (L * per_layer + 34 * d) / GB


print(f"GPU: {args.gpu_gb} GB | batch {args.batch} x seq {args.seq_len} | gradient checkpointing on\n")
print(f"{'model':14s} {'full FT':>9s} {'LoRA bf16':>10s} {'QLoRA 4-bit':>12s}   verdict")
for name, (N, d, L, lora_p, V) in MODELS.items():
    # logits: bf16 output + fp32 copy for the loss + its gradient ~ 10 bytes per token per vocab entry
    logits = args.seq_len * args.batch * V * 10 / GB
    act = activations(d, L) + logits
    cuda_overhead = 0.8
    full = (18 * N) / GB + act + cuda_overhead
    lora = (2 * N + 18 * lora_p) / GB + act + cuda_overhead
    qlora = (0.53 * N + 18 * lora_p) / GB + act + cuda_overhead
    fits = [m for m, v in [("full", full), ("LoRA", lora), ("QLoRA", qlora)] if v < args.gpu_gb * 0.92]
    verdict = ("fits: " + ", ".join(fits)) if fits else "too big — use a smaller model"
    print(f"{name:14s} {full:8.1f}G {lora:9.1f}G {qlora:11.1f}G   {verdict}")
print("\nThese are estimates (±20%). The real number is printed by train scripts as 'peak GPU memory'.")
