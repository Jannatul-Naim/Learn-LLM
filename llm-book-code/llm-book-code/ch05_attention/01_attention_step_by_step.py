"""Chapter 5.1-5.4 — Scaled dot-product attention, one step at a time, in NumPy.

A 4-token sentence, d_model = 8, one head. Every intermediate matrix is printed so you
can follow the math in the book line by line.

Run:  python ch05_attention/01_attention_step_by_step.py
"""
import numpy as np

np.set_printoptions(precision=3, suppress=True)
rng = np.random.default_rng(0)

tokens = ["the", "cat", "sat", "down"]
T, d_model, d_k = 4, 8, 4

X = rng.normal(size=(T, d_model))                 # token embeddings (rows)
W_q = rng.normal(size=(d_model, d_k)) / np.sqrt(d_model)
W_k = rng.normal(size=(d_model, d_k)) / np.sqrt(d_model)
W_v = rng.normal(size=(d_model, d_k)) / np.sqrt(d_model)

# Step 1: project every token into a query, key and value
Q, K, V = X @ W_q, X @ W_k, X @ W_v
print("Q (what each token is looking for):\n", Q)

# Step 2: compare every query with every key -> T x T score matrix
S = Q @ K.T / np.sqrt(d_k)
print("\nScores S = QK^T / sqrt(d_k)   (row i: how much token i attends to token j)\n", S)

# Step 3: causal mask — token i may only look at tokens j <= i
mask = np.triu(np.ones((T, T), dtype=bool), k=1)
S_masked = np.where(mask, -np.inf, S)
print("\nMasked scores (future = -inf):\n", S_masked)

# Step 4: row-wise softmax -> attention weights (each row sums to 1)
A = np.exp(S_masked - S_masked.max(1, keepdims=True))
A = A / A.sum(1, keepdims=True)
print("\nAttention weights A:")
print("        " + "  ".join(f"{t:>6s}" for t in tokens))
for t, row in zip(tokens, A):
    print(f"{t:>6s}  " + "  ".join(f"{x:6.3f}" for x in row))

# Step 5: weighted sum of values
Y = A @ V
print("\nOutput Y = A V (each token's new, context-aware vector):\n", Y)

# Check against PyTorch's fused kernel
import torch
import torch.nn.functional as F
y_torch = F.scaled_dot_product_attention(torch.tensor(Q)[None], torch.tensor(K)[None],
                                         torch.tensor(V)[None], is_causal=True)[0].numpy()
print("\nMatches torch.nn.functional.scaled_dot_product_attention:", np.allclose(Y, y_torch, atol=1e-6))

# What happens WITHOUT the 1/sqrt(d) scaling when d is large?
d_big = 512
q, k = rng.normal(size=(1, d_big)), rng.normal(size=(16, d_big))
for name, scale in [("no scaling", 1.0), ("1/sqrt(d)", 1 / np.sqrt(d_big))]:
    s = (q @ k.T * scale)[0]
    p = np.exp(s - s.max()); p /= p.sum()
    print(f"{name:11s}: max attention weight = {p.max():.3f}  (entropy {-(p * np.log(p + 1e-12)).sum():.2f} nats)")
print("-> without scaling, softmax collapses to a near one-hot: gradients vanish.")
