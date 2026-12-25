"""Chapter 1.4-1.5 — Softmax, numerical stability, cross-entropy and its gradient (p - y).

Run:  python ch01_math_foundations/02_softmax_cross_entropy.py
"""
import numpy as np
import torch
import torch.nn.functional as F


def softmax_naive(z):
    e = np.exp(z)
    return e / e.sum()


def softmax_stable(z):
    # softmax(z) = softmax(z - c) for any constant c; choose c = max(z) so exp() <= 1
    e = np.exp(z - z.max())
    return e / e.sum()


def logsumexp(z):
    m = z.max()
    return m + np.log(np.exp(z - m).sum())


z = np.array([2.0, 1.0, 0.1])
print("logits           :", z)
print("softmax          :", softmax_stable(z).round(4), " sum =", softmax_stable(z).sum())

big = np.array([1000.0, 999.0, 998.0])
with np.errstate(over="ignore", invalid="ignore"):
    print("\nnaive softmax of [1000, 999, 998]  :", softmax_naive(big))
print("stable softmax of [1000, 999, 998] :", softmax_stable(big).round(4))
print("  (same as softmax([2,1,0]) — softmax only cares about differences)")

print("\nTemperature: softmax(z / T)")
for T in [0.25, 0.5, 1.0, 2.0, 5.0]:
    print(f"  T={T:<4}  {softmax_stable(z / T).round(3)}")

# ---- Cross-entropy ------------------------------------------------------
y = 0  # index of the correct class
p = softmax_stable(z)
ce = -np.log(p[y])
ce_via_lse = logsumexp(z) - z[y]       # the numerically stable form used in practice
print(f"\nCross-entropy  -log p_y      = {ce:.6f}")
print(f"Cross-entropy  LSE(z) - z_y  = {ce_via_lse:.6f}")

# ---- Gradient: dL/dz = softmax(z) - onehot(y) ---------------------------
zt = torch.tensor(z, requires_grad=True)
loss = F.cross_entropy(zt.unsqueeze(0), torch.tensor([y]))
loss.backward()
onehot = np.eye(len(z))[y]
print("\nautograd gradient dL/dz :", zt.grad.numpy().round(6))
print("analytic  p - y          :", (p - onehot).round(6))
print("-> the gradient pushes the correct logit up by (1-p_y) and every other logit down by p_j")

# ---- Perplexity ---------------------------------------------------------
print("\nPerplexity = exp(mean cross-entropy):")
V = 50000
print(f"  uniform guess over {V} tokens -> loss {np.log(V):.3f}, perplexity {V}")
for loss in [4.0, 3.0, 2.0, 1.0]:
    print(f"  loss {loss:.1f} -> perplexity {np.exp(loss):7.2f}  ('choosing among ~{np.exp(loss):.0f} tokens')")
