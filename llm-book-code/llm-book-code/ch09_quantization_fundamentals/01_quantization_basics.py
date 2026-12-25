"""Chapter 9 — Quantization fundamentals, measured.

  1. symmetric vs asymmetric on a skewed tensor
  2. error vs bit-width: theory  MSE ≈ Δ²/12  and  SQNR ≈ 6.02·b dB
  3. granularity: per-tensor vs per-channel vs per-group
  4. the outlier problem

Run:  python ch09_quantization_fundamentals/01_quantization_basics.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from llmbook.quant import quantize_asymmetric, quantize_groupwise, quantize_symmetric, sqnr_db

torch.manual_seed(0)
OUT = Path(__file__).parent

# ---- 0. A worked example by hand ------------------------------------------------
x = torch.tensor([0.5, -1.2, 0.03, 2.4, -0.7])
deq, q, s = quantize_symmetric(x, 8)
print("Worked example (int8 symmetric):")
print(f"  x      = {[round(v, 4) for v in x.tolist()]}")
print(f"  scale  = max|x|/127 = {x.abs().max():.2f}/127 = {s.item():.6f}")
print(f"  q      = round(x/scale) = {q.tolist()}")
print(f"  x_hat  = q*scale = {[round(v, 4) for v in deq.tolist()]}")
print(f"  error  = {[round(v, 4) for v in (x - deq).tolist()]}  (|error| <= scale/2 = {s.item() / 2:.4f})")

# ---- 1. symmetric vs asymmetric ------------------------------------------------
relu_like = torch.relu(torch.randn(10000)) * 3          # all >= 0, like ReLU activations
for name, fn in [("symmetric ", quantize_symmetric), ("asymmetric", quantize_asymmetric)]:
    d, _, _ = fn(relu_like, 4)
    print(f"\n4-bit {name} on non-negative data: SQNR = {sqnr_db(relu_like, d):5.2f} dB, "
          f"distinct levels used = {d.unique().numel()}")
print("-> symmetric wastes half its levels on negative values that never occur.")

# ---- 2. error vs bits ---------------------------------------------------------------
w = torch.randn(4096, 4096) * 0.02                      # LLM-like weight matrix
print(f"\n{'bits':>4s} {'MSE measured':>14s} {'Δ²/12 theory':>14s} {'SQNR dB':>8s}")
rows = []
for b in [8, 6, 5, 4, 3, 2]:
    d, _, s = quantize_symmetric(w, b, dim=1)
    mse = (w - d).pow(2).mean().item()
    theory = (s.pow(2) / 12).mean().item()
    rows.append((b, sqnr_db(w, d)))
    print(f"{b:4d} {mse:14.3e} {theory:14.3e} {sqnr_db(w, d):8.2f}")
print("-> every bit removed costs ~6 dB: the error power grows 4x per bit (Δ doubles, Δ² quadruples).")

# ---- 3. granularity -----------------------------------------------------------------
w = torch.randn(1024, 1024) * 0.02
w *= torch.logspace(-0.5, 0.5, 1024).unsqueeze(1)          # rows with different scales (realistic)
print("\nGranularity at 4 bits (same matrix):")
for name, d in [("per-tensor", quantize_symmetric(w, 4)[0]),
                ("per-channel (row)", quantize_symmetric(w, 4, dim=1)[0]),
                ("per-group g=128", quantize_groupwise(w, 4, 128)[0]),
                ("per-group g=32", quantize_groupwise(w, 4, 32)[0])]:
    print(f"  {name:18s} SQNR {sqnr_db(w, d):6.2f} dB")

# ---- 4. outliers ----------------------------------------------------------------------
w = torch.randn(1024) * 0.02
w_out = w.clone(); w_out[7] = 1.0                       # one outlier 50x larger than typical
for name, t in [("no outlier ", w), ("one outlier", w_out)]:
    d, _, s = quantize_symmetric(t, 8)
    keep = torch.arange(1024) != 7                      # measure quality on the NORMAL weights
    zeroed = ((d[keep] == 0) & (t[keep] != 0)).float().mean().item()
    print(f"\nint8 per-tensor, {name}: scale={s.item():.5f}, SQNR of the normal weights "
          f"{sqnr_db(t[keep], d[keep]):5.2f} dB, {zeroed:.0%} of them rounded to 0")
print("-> a single outlier stretches the scale and destroys resolution for everything else.")

# ---- figure: quantization grid ------------------------------------------------------------
v = torch.linspace(-1, 1, 1000)
fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
for b in [2, 3, 4]:
    ax[0].plot(v, quantize_symmetric(v, b)[0], label=f"{b}-bit")
ax[0].plot(v, v, "k--", lw=.8, label="identity")
ax[0].set_title("Symmetric quantizer staircase"); ax[0].legend(); ax[0].set_xlabel("x")
ax[1].plot([r[0] for r in rows], [r[1] for r in rows], "o-")
ax[1].set_xlabel("bits"); ax[1].set_ylabel("SQNR (dB)"); ax[1].set_title("Quality vs bit-width"); ax[1].grid(alpha=.3)
plt.tight_layout(); plt.savefig(OUT / "quantizer.png", dpi=150)
print(f"\nSaved {OUT / 'quantizer.png'}")
