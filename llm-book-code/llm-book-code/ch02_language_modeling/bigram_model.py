"""Chapter 2 — The simplest language model: a character bigram model, two ways.

  1. Counting:   P(next | current) = count(current, next) / count(current)
  2. Learning:   a single weight matrix trained with gradient descent on cross-entropy.
Both converge to the same model — maximum likelihood estimation (MLE) is just
"make the observed data as probable as possible".

Run:  python ch02_language_modeling/bigram_model.py
"""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn.functional as F

from llmbook.utils import load_shakespeare, seed_everything

seed_everything(0)
text = load_shakespeare()
chars = sorted(set(text))
V = len(chars)
stoi = {c: i for i, c in enumerate(chars)}
itos = {i: c for c, i in stoi.items()}
data = torch.tensor([stoi[c] for c in text])
n = int(0.9 * len(data))
train, val = data[:n], data[n:]
print(f"corpus: {len(text):,} characters, vocabulary: {V} characters")

# ---------------- 1. Counting -------------------------------------------
counts = torch.zeros(V, V)
counts.index_put_((train[:-1], train[1:]), torch.ones(len(train) - 1), accumulate=True)
P = (counts + 1) / (counts + 1).sum(1, keepdim=True)       # +1 = Laplace smoothing


def nll(P, seq):
    return -torch.log(P[seq[:-1], seq[1:]]).mean().item()


val_loss = nll(P, val)
print(f"\n[counting] val loss = {val_loss:.4f} nats/char, perplexity = {math.exp(val_loss):.2f}")
print(f"           (uniform baseline: loss {math.log(V):.4f}, perplexity {V})")
print("           P(next | 'q') top-3:",
      [(itos[i.item()], round(P[stoi['q'], i].item(), 3)) for i in P[stoi['q']].topk(3).indices])


def sample(P, start="T", n=200):
    out, i = [start], stoi[start]
    g = torch.Generator().manual_seed(42)
    for _ in range(n):
        i = torch.multinomial(P[i], 1, generator=g).item()
        out.append(itos[i])
    return "".join(out)


print("\n[counting] sample:\n" + sample(P))

# ---------------- 2. Gradient descent ---------------------------------------
W = torch.zeros(V, V, requires_grad=True)       # logits table: row = current char
opt = torch.optim.Adam([W], lr=0.1)
for step in range(301):
    idx = torch.randint(0, len(train) - 1, (4096,))
    x, y = train[idx], train[idx + 1]
    loss = F.cross_entropy(W[x], y)             # == -mean log softmax(W[x])[y]
    opt.zero_grad()
    loss.backward()
    opt.step()
    if step % 100 == 0:
        with torch.no_grad():
            vl = F.cross_entropy(W[val[:-1]], val[1:]).item()
        print(f"[gradient] step {step:3d}  train {loss.item():.4f}  val {vl:.4f}")

with torch.no_grad():
    P_learned = F.softmax(W, dim=1)
    kl = (P * (P.log() - P_learned.log())).sum(1).mean().item()
print(f"\nAverage KL(P_counts || P_learned) = {kl:.4f}  -> the learned model ~ the counted model")
print("A bigram only sees 1 character of context. Transformers see thousands (Chapters 5-7).")
