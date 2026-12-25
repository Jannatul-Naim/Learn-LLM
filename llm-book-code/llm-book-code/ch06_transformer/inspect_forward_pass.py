"""Chapter 6 — Trace one forward pass through our GPT: shapes and the residual stream.

Run:  python ch06_transformer/inspect_forward_pass.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from llmbook.model import GPT, GPTConfig

torch.manual_seed(0)
cfg = GPTConfig(vocab_size=1024, block_size=64, n_layer=4, n_head=6, n_kv_head=2, n_embd=384)
model = GPT(cfg).eval()
idx = torch.randint(0, cfg.vocab_size, (2, 16))         # batch of 2 sequences, 16 tokens each

print("Module tree of one block:\n", model.blocks[0], "\n")

shapes = []
def hook(name):
    def fn(mod, inp, out):
        shapes.append((name, tuple(inp[0].shape), tuple(out.shape)))
    return fn

for name, mod in model.named_modules():
    if name.startswith("blocks.0.") and isinstance(mod, torch.nn.Linear) or name in ("tok_emb", "norm", "lm_head"):
        mod.register_forward_hook(hook(name))

with torch.no_grad():
    logits, _ = model(idx, targets=idx)
print(f"{'module':28s} {'input shape':>16s} -> {'output shape':>16s}")
for n, i, o in shapes:
    print(f"{n:28s} {str(i):>16s} -> {str(o):>16s}")

# Residual stream norm after each block
x = model.tok_emb(idx)
cos, sin = model.rope_cos[:16], model.rope_sin[:16]
print("\nResidual stream RMS after each block (it grows as blocks write into it):")
print(f"  embedding: {x.pow(2).mean().sqrt():.4f}")
with torch.no_grad():
    for i, blk in enumerate(model.blocks):
        x = blk(x, cos, sin)
        print(f"  block {i}:   {x.pow(2).mean().sqrt():.4f}")
print(f"\nlogits shape {tuple(logits.shape)} = (batch, seq_len, vocab): one distribution per position")
