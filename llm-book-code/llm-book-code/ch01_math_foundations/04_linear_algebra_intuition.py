"""Chapter 1.2 — Linear algebra that LLMs actually use.

  (a) dot product = similarity            -> the core of attention
  (b) variance of q·k grows with d        -> why attention divides by sqrt(d)
  (c) SVD and low-rank approximation      -> the idea behind LoRA
  (d) matmul cost                          -> FLOPs counting

Run:  python ch01_math_foundations/04_linear_algebra_intuition.py
"""
import numpy as np

rng = np.random.default_rng(0)

# (a) cosine similarity -----------------------------------------------------
king, queen, apple = rng.normal(size=64), None, rng.normal(size=64)
queen = king + 0.3 * rng.normal(size=64)            # a "nearby" vector
cos = lambda a, b: a @ b / (np.linalg.norm(a) * np.linalg.norm(b))
print("(a) cosine(king, queen) =", round(cos(king, queen), 3), "  cosine(king, apple) =", round(cos(king, apple), 3))

# (b) dot-product variance ---------------------------------------------------
print("\n(b) If q,k have i.i.d. N(0,1) entries, Var(q·k) = d:")
for d in [16, 64, 256, 1024]:
    q, k = rng.normal(size=(20000, d)), rng.normal(size=(20000, d))
    dots = (q * k).sum(1)
    print(f"   d={d:5d}  Var(q·k)={dots.var():8.1f}   Var(q·k/sqrt(d))={(dots / np.sqrt(d)).var():.3f}")
print("   -> dividing by sqrt(d) keeps attention logits at unit variance, so softmax doesn't saturate.")

# (c) SVD / low rank -----------------------------------------------------------
print("\n(c) Low-rank approximation with SVD (Eckart-Young theorem)")
d = 512
A = rng.normal(size=(d, 8)) @ rng.normal(size=(8, d))      # a matrix that is truly rank 8
A += 0.05 * rng.normal(size=(d, d))                         # plus small noise
U, S, Vt = np.linalg.svd(A)
for r in [1, 4, 8, 16, 64]:
    Ar = (U[:, :r] * S[:r]) @ Vt[:r]
    err = np.linalg.norm(A - Ar) / np.linalg.norm(A)
    params = r * (d + d)
    print(f"   rank {r:3d}: relative error {err:.4f}   params {params:7d} vs full {d * d}  ({params / (d * d):.1%})")
print("   -> a weight UPDATE ΔW that is ~low-rank can be stored as B@A with far fewer numbers (LoRA, Ch. 11).")

# (d) FLOPs of matmul ------------------------------------------------------------
m, k, n = 4096, 4096, 4096
print(f"\n(d) (m×k)@(k×n) costs 2·m·k·n FLOPs = {2 * m * k * n / 1e9:.1f} GFLOP for m=k=n=4096")
