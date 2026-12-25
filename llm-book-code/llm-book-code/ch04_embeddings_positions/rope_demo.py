"""Chapter 4 — Positional information: sinusoidal encodings and Rotary Position Embeddings (RoPE).

Checks numerically the key property of RoPE:
    <R(m) q, R(n) k>  depends only on the offset (m - n)
and shows the long-range decay of RoPE attention scores. Saves two figures.

Run:  python ch04_embeddings_positions/rope_demo.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from llmbook.model import apply_rope, rope_cache

OUT = Path(__file__).parent
torch.manual_seed(0)
d = 64

# --- 1. Relative-position property -------------------------------------------
cos, sin = rope_cache(512, d)
q, k = torch.randn(d), torch.randn(d)


def rot(x, pos):
    return apply_rope(x.view(1, 1, 1, d), cos[pos:pos + 1], sin[pos:pos + 1]).view(d)


print("Score <R(m)q, R(n)k> for pairs with the same offset m-n = 5:")
for m, n in [(5, 0), (50, 45), (300, 295)]:
    print(f"  m={m:3d}, n={n:3d}: {torch.dot(rot(q, m), rot(k, n)).item():+.6f}")
print("Different offsets give different scores:")
for m, n in [(10, 0), (100, 0)]:
    print(f"  m={m:3d}, n={n:3d}: {torch.dot(rot(q, m), rot(k, n)).item():+.6f}")
print(f"Rotation preserves length: |q|={q.norm():.4f}  |R(100)q|={rot(q, 100).norm():.4f}")

# --- 2. Long-range decay ----------------------------------------------------------
ones = torch.ones(d)
offsets = torch.arange(0, 512)
scores = torch.stack([torch.dot(rot(ones, int(o)), rot(ones, 0)) for o in offsets])
plt.figure(figsize=(7, 3))
plt.plot(offsets, scores / scores[0])
plt.xlabel("relative distance m - n"); plt.ylabel("normalized score")
plt.title("RoPE: score between identical vectors decays with distance")
plt.tight_layout(); plt.savefig(OUT / "rope_decay.png", dpi=150)

# --- 3. Sinusoidal encoding heatmap --------------------------------------------------
T = 128
pos = torch.arange(T).unsqueeze(1)
i = torch.arange(0, d, 2)
angle = pos / (10000 ** (i / d))
pe = torch.zeros(T, d)
pe[:, 0::2], pe[:, 1::2] = torch.sin(angle), torch.cos(angle)
plt.figure(figsize=(7, 3))
plt.imshow(pe.T, aspect="auto", cmap="RdBu")
plt.xlabel("position"); plt.ylabel("dimension"); plt.colorbar()
plt.title("Sinusoidal positional encoding (Vaswani et al., 2017)")
plt.tight_layout(); plt.savefig(OUT / "sinusoidal_pe.png", dpi=150)
print(f"\nSaved figures to {OUT}")
