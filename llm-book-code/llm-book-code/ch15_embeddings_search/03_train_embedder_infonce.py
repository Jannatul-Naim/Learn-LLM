"""Chapter 15.3 — Train a (tiny) embedding model with contrastive learning: InfoNCE with in-batch negatives.

Bi-encoder f(x) = normalize(W · features(x)). For a batch of B (question, answer) pairs,
the B×B similarity matrix S_ij = f(q_i)·f(a_j)/τ should have its largest value on the diagonal:
    L = ½ [ CE(S, diag) + CE(Sᵀ, diag) ]        (every other answer in the batch is a negative)

Data: data/novamart_support.csv. We train on 60 pairs and test retrieval of the 15 held-out
questions' answers among ALL 75 answers.

Run:  python ch15_embeddings_search/03_train_embedder_infonce.py
"""
import csv
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
import torch.nn.functional as F

from llmbook.search import HashingEmbedder
from llmbook.utils import DATA, seed_everything

seed_everything(0)
rows = list(csv.DictReader(open(DATA / "novamart_support.csv", encoding="utf-8")))
random.Random(0).shuffle(rows)
train, test = rows[:60], rows[60:]
answers = [r["answer"] for r in rows]                       # retrieval corpus: all 75 answers

hasher = HashingEmbedder(dim=2048)
Fq = torch.tensor(hasher.encode([r["question"] for r in rows]))
Fa = torch.tensor(hasher.encode(answers))
train_idx = list(range(60))
test_idx = list(range(60, 75))


class BiEncoder(torch.nn.Module):
    def __init__(self, d_in=2048, d_out=256):
        super().__init__()
        self.proj = torch.nn.Linear(d_in, d_out, bias=False)
        torch.nn.init.normal_(self.proj.weight, std=d_in ** -0.5)   # ≈ random projection at start

    def forward(self, x):
        return F.normalize(self.proj(x), dim=-1)


def evaluate(enc_q, enc_a, idx):
    """Rank all 75 answers for each test question; the correct one has the same index."""
    with torch.no_grad():
        S = enc_q(Fq[idx]) @ enc_a(Fa).T
    ranks = (S > S[torch.arange(len(idx)), torch.tensor(idx)].unsqueeze(1)).sum(1) + 1
    return (ranks == 1).float().mean().item(), (ranks <= 3).float().mean().item(), (1 / ranks.float()).mean().item()


ident = lambda x: x
r1, r3, mrr = evaluate(ident, ident, test_idx)
print(f"raw hashing features   : held-out R@1 {r1:.2f}  R@3 {r3:.2f}  MRR {mrr:.2f}")

for tau in [0.05, 0.5]:
    seed_everything(0)
    model = BiEncoder()
    with torch.no_grad():
        r1, r3, mrr = evaluate(model, model, test_idx)
    print(f"\nτ={tau}: random projection (step 0): R@1 {r1:.2f}  R@3 {r3:.2f}  MRR {mrr:.2f}")
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)
    for step in range(1, 301):
        batch = random.sample(train_idx, 16)
        q, a = model(Fq[batch]), model(Fa[batch])
        S = q @ a.T / tau                                         # (16, 16) similarity matrix
        target = torch.arange(len(batch))
        loss = 0.5 * (F.cross_entropy(S, target) + F.cross_entropy(S.T, target))
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 100 == 0:
            r1, r3, mrr = evaluate(model, model, test_idx)
            tr1, _, _ = evaluate(model, model, train_idx)
            print(f"  step {step}: loss {loss.item():.3f} | train R@1 {tr1:.2f} | held-out R@1 {r1:.2f}  "
                  f"R@3 {r3:.2f}  MRR {mrr:.2f}")

print("\nLesson: the loss reaches ~0 and TRAIN retrieval is perfect, but held-out retrieval gets WORSE than")
print("the raw features: 60 pairs about 60 different topics teach nothing that transfers to new topics.")
print("Contrastive embedders need huge, diverse data (bge/e5 saw ~1 billion pairs). In practice you start")
print("from a pretrained model and fine-tune it with thousands of in-domain pairs: 04_finetune_sentence_transformer.py")
