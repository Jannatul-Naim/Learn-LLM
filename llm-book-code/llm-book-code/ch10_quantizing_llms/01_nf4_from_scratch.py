"""Chapter 10.2 — NormalFloat-4 (NF4) and double quantization from scratch.

  1. Build the 16 NF4 levels from Normal quantiles and compare with bitsandbytes' table.
  2. Show NF4 beats uniform INT4 on normally-distributed weights (and why).
  3. Double quantization: bits/parameter accounting.

Run:  python ch10_quantizing_llms/01_nf4_from_scratch.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from llmbook.quant import (NF4_BNB, build_nf4_codebook, double_quantize_absmax, nf4_bits_per_param,
                           quantize_codebook, quantize_groupwise, sqnr_db)

OUT = Path(__file__).parent
torch.manual_seed(0)

ours = build_nf4_codebook()
print("NF4 levels (ours vs bitsandbytes):")
for a, b in zip(ours.tolist(), NF4_BNB.tolist()):
    print(f"  {a:+.6f}   {b:+.6f}")
print("max difference:", (ours - NF4_BNB).abs().max().item())

# INT4 uniform levels in the same [-1, 1] range (symmetric absmax uses -7..7)
int4_levels = torch.arange(-7, 8) / 7

w = torch.randn(2048, 2048) * 0.02          # weights are ~ N(0, σ²)
deq_nf4, idx, absmax = quantize_codebook(w, NF4_BNB, block_size=64)
deq_int4, q_int4, _ = quantize_groupwise(w, 4, 64)
print(f"\nBlocksize 64, Gaussian weights:")
print(f"  INT4 (uniform, absmax) SQNR = {sqnr_db(w, deq_int4):.2f} dB")
print(f"  NF4  (normal quantiles) SQNR = {sqnr_db(w, deq_nf4):.2f} dB")
counts = torch.bincount(idx.flatten().long(), minlength=16).float()
c4 = torch.bincount((q_int4.flatten().long() + 7), minlength=15).float()
ent = lambda c: -(c / c.sum() * (c / c.sum()).clamp_min(1e-12).log2()).sum().item()
print(f"  entropy of the codes actually used: INT4 {ent(c4):.2f} bits, NF4 {ent(counts):.2f} bits (max 4.00)")
print("  -> NF4's levels are used more evenly, so each 4-bit code carries more information.")

# Double quantization
dq = double_quantize_absmax(absmax)
deq_dq = (NF4_BNB[idx.long()] * dq.unsqueeze(1)).reshape(w.shape)
print(f"\n  NF4 + double quant SQNR = {sqnr_db(w, deq_dq):.2f} dB  (almost no extra loss)")
print(f"  bits/param: NF4 = {nf4_bits_per_param(64, False):.3f}, NF4+DQ = {nf4_bits_per_param(64, True):.3f}")
for n, name in [(7.61e9, "Qwen2.5-7B")]:
    print(f"  {name}: NF4 {n * nf4_bits_per_param(64, False) / 8 / 1024**3:.2f} GB  ->  "
          f"NF4+DQ {n * nf4_bits_per_param(64, True) / 8 / 1024**3:.2f} GB  "
          f"(saves {n * (nf4_bits_per_param(64, False) - nf4_bits_per_param(64, True)) / 8 / 1024**2:.0f} MB)")

# Figure
fig, ax = plt.subplots(figsize=(8, 3))
xs = torch.linspace(-1, 1, 400)
ax.plot(xs, torch.exp(-xs**2 / (2 * 0.35**2)), color="0.7", label="normalized weight density")
ax.vlines(NF4_BNB, 0, 1, color="C0", lw=1.5, label="NF4 levels")
ax.vlines(int4_levels, -0.25, 0, color="C3", lw=1.5, label="INT4 levels")
ax.set_yticks([]); ax.set_xlabel("normalized weight value (w / absmax)")
ax.legend(loc="upper right", fontsize=8); ax.set_title("NF4 puts more levels where weights actually are")
plt.tight_layout(); plt.savefig(OUT / "nf4_levels.png", dpi=150)
print(f"\nSaved {OUT / 'nf4_levels.png'}")
