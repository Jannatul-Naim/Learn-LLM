"""Chapter 15.4 — Approximate nearest-neighbour (ANN) search: speed vs recall.

100k clustered unit vectors (like real embeddings). We compare
  exact (FlatIndex)  |  our IVF from scratch (nprobe sweep)  |  FAISS IVF and HNSW (if installed)
Recall@10 = fraction of the true 10 nearest neighbours that the index returns.

Run:  python ch15_embeddings_search/02_vector_index_ann.py
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from llmbook.search import FlatIndex, IVFIndex

rng = np.random.default_rng(0)
N, d, n_clusters, Q, K = 100_000, 128, 200, 200, 10
centers = rng.normal(size=(n_clusters, d))
X = centers[rng.integers(0, n_clusters, N)] + 1.5 * rng.normal(size=(N, d))   # heavy overlap, like real embeddings
X = (X / np.linalg.norm(X, axis=1, keepdims=True)).astype(np.float32)
queries = X[rng.choice(N, Q, replace=False)] + 0.05 * rng.normal(size=(Q, d)).astype(np.float32)
queries /= np.linalg.norm(queries, axis=1, keepdims=True)

truth = np.argsort(-(queries @ X.T), axis=1)[:, :K]          # exact answers, computed once


def evaluate(name, search_fn):
    t = time.perf_counter()
    results = [search_fn(q) for q in queries]
    ms = (time.perf_counter() - t) / Q * 1000
    rec = np.mean([len(set(r) & set(tr)) / K for r, tr in zip(results, truth)])
    print(f"{name:34s} recall@10 {rec:5.3f}   {ms:7.3f} ms/query")


print(f"{N:,} vectors, d={d}, {Q} queries\n")
flat = FlatIndex(X)
evaluate("exact (numpy, brute force)", lambda q: [i for i, _ in flat.search(q, K)])

t = time.perf_counter()
ivf = IVFIndex(X, nlist=256)
print(f"(our IVF: k-means with 256 cells trained in {time.perf_counter() - t:.1f}s)")
for nprobe in [1, 4, 16]:
    evaluate(f"our IVF nlist=256 nprobe={nprobe}", lambda q, p=nprobe: [i for i, _ in ivf.search(q, K, p)])

try:
    import faiss
    fx = faiss.IndexFlatIP(d); fx.add(X)
    evaluate("faiss IndexFlatIP (exact)", lambda q: fx.search(q[None], K)[1][0])
    quant = faiss.IndexFlatIP(d)
    fivf = faiss.IndexIVFFlat(quant, d, 256, faiss.METRIC_INNER_PRODUCT)
    fivf.train(X); fivf.add(X)
    for nprobe in [1, 4, 16]:
        fivf.nprobe = nprobe
        evaluate(f"faiss IVFFlat nprobe={nprobe}", lambda q: fivf.search(q[None], K)[1][0])
    t = time.perf_counter()
    hnsw = faiss.IndexHNSWFlat(d, 32, faiss.METRIC_INNER_PRODUCT)
    hnsw.add(X)
    print(f"(faiss HNSW M=32 built in {time.perf_counter() - t:.1f}s)")
    for ef in [16, 64, 256]:
        hnsw.hnsw.efSearch = ef
        evaluate(f"faiss HNSW efSearch={ef}", lambda q: hnsw.search(q[None], K)[1][0])
except ImportError:
    print("\n(pip install faiss-cpu to compare with FAISS IVF and HNSW)")
