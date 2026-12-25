"""Search from scratch (Chapter 15): BM25, embedders, vector indexes, hybrid fusion, metrics.

Everything here runs offline with NumPy. Real embedding / reranker models
(sentence-transformers) plug into the same interfaces.
"""
from __future__ import annotations

import hashlib
import math
import re
from collections import Counter, defaultdict

import numpy as np

STOPWORDS = set("""a an the and or but if of to in on at for from by with is are was were be been being
do does did can could will would should may might i you he she it we they me my your our their this that
these those there here what which who whom how when where why not no yes so as than then too very just
about into over after before am have has had any all some""".split())


def tokenize(text: str, remove_stopwords: bool = True) -> list[str]:
    """Lowercase word tokens with a tiny plural-stripping 'stemmer' (bags -> bag)."""
    toks = re.findall(r"[a-z0-9]+", text.lower())
    out = []
    for t in toks:
        if remove_stopwords and t in STOPWORDS:
            continue
        if len(t) > 3 and t.endswith("s") and not t.endswith("ss"):
            t = t[:-1]
        out.append(t)
    return out


# ---------------------------------------------------------------------------- BM25
class BM25:
    """Okapi BM25 (Robertson et al.). score(q,d) = Σ_t idf(t) · f(t,d)(k1+1) / (f(t,d) + k1(1 - b + b|d|/avgdl))"""

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b

    def fit(self, docs: list[str]):
        self.docs_tok = [tokenize(d) for d in docs]
        self.N = len(docs)
        self.doc_len = np.array([len(d) for d in self.docs_tok], dtype=float)
        self.avgdl = self.doc_len.mean()
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)   # inverted index
        for i, toks in enumerate(self.docs_tok):
            for t, f in Counter(toks).items():
                self.postings[t].append((i, f))
        self.idf = {t: math.log(1 + (self.N - len(p) + 0.5) / (len(p) + 0.5)) for t, p in self.postings.items()}
        return self

    def scores(self, query: str) -> np.ndarray:
        s = np.zeros(self.N)
        for t in tokenize(query):
            for i, f in self.postings.get(t, []):
                denom = f + self.k1 * (1 - self.b + self.b * self.doc_len[i] / self.avgdl)
                s[i] += self.idf[t] * f * (self.k1 + 1) / denom
        return s

    def search(self, query: str, k: int = 5) -> list[tuple[int, float]]:
        s = self.scores(query)
        top = np.argsort(-s)[:k]
        return [(int(i), float(s[i])) for i in top if s[i] > 0]


# ---------------------------------------------------------------------------- embedders
class HashingEmbedder:
    """Offline 'embedding': hashed word + character n-gram features, sublinear TF, L2-normalized.

    It captures spelling overlap (refund/refunds/refunded) but NOT meaning (wallet ≠ bKash).
    Use it to run everything without downloads; use SentenceTransformerEmbedder for real work.
    """

    def __init__(self, dim: int = 2048, ngram=(3, 5)):
        self.dim, self.ngram = dim, ngram

    def _features(self, text):
        feats = Counter()
        for w in tokenize(text):
            feats["w:" + w] += 2
            padded = f"<{w}>"
            for n in range(self.ngram[0], self.ngram[1] + 1):
                for i in range(len(padded) - n + 1):
                    feats["c:" + padded[i:i + n]] += 1
        return feats

    def encode(self, texts, is_query: bool = False) -> np.ndarray:
        if isinstance(texts, str):
            texts = [texts]
        X = np.zeros((len(texts), self.dim), dtype=np.float32)
        for r, t in enumerate(texts):
            for f, c in self._features(t).items():
                h = int(hashlib.md5(f.encode()).hexdigest()[:8], 16)
                sign = 1.0 if (h >> 31) & 1 else -1.0           # signed hashing reduces collision bias
                X[r, h % self.dim] += sign * (1 + math.log(c))
        return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)


class SentenceTransformerEmbedder:
    """Real dense embeddings. Good choices (all on Hugging Face):
       BAAI/bge-small-en-v1.5   (English, 33M params, fast)        prefixes: query "Represent this sentence for searching relevant passages: "
       intfloat/multilingual-e5-small (100 languages incl. Bangla) prefixes: "query: " / "passage: "
       BAAI/bge-m3              (multilingual, 568M, long docs)     no prefixes
       Qwen/Qwen3-Embedding-0.6B (multilingual, strong)             see its model card for the query instruction
    """

    PREFIXES = {
        "BAAI/bge-small-en-v1.5": ("Represent this sentence for searching relevant passages: ", ""),
        "BAAI/bge-base-en-v1.5": ("Represent this sentence for searching relevant passages: ", ""),
        "intfloat/multilingual-e5-small": ("query: ", "passage: "),
        "intfloat/multilingual-e5-base": ("query: ", "passage: "),
    }

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5", device: str | None = None):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model_name, device=device)
        self.q_prefix, self.p_prefix = self.PREFIXES.get(model_name, ("", ""))

    def encode(self, texts, is_query: bool = False) -> np.ndarray:
        if isinstance(texts, str):
            texts = [texts]
        prefix = self.q_prefix if is_query else self.p_prefix
        return self.model.encode([prefix + t for t in texts], normalize_embeddings=True,
                                 convert_to_numpy=True, batch_size=32).astype(np.float32)


def make_embedder(name: str | None):
    """'hashing' (offline) or any sentence-transformers model name."""
    if not name or name == "hashing":
        return HashingEmbedder()
    return SentenceTransformerEmbedder(name)


# ---------------------------------------------------------------------------- vector indexes
class FlatIndex:
    """Exact nearest-neighbour search: cosine similarity = dot product of unit vectors. O(N·d) per query."""

    def __init__(self, vectors: np.ndarray):
        self.X = vectors.astype(np.float32)

    def search(self, q: np.ndarray, k: int = 5):
        s = self.X @ q.reshape(-1)
        top = np.argpartition(-s, min(k, len(s) - 1))[:k]
        top = top[np.argsort(-s[top])]
        return [(int(i), float(s[i])) for i in top]


def kmeans(X: np.ndarray, k: int, iters: int = 20, seed: int = 0):
    """Spherical k-means (cosine). Returns unit-norm centroids and assignments."""
    rng = np.random.default_rng(seed)
    C = X[rng.choice(len(X), k, replace=False)].copy()
    for _ in range(iters):
        assign = np.argmax(X @ C.T, axis=1)
        for j in range(k):
            m = X[assign == j]
            if len(m):
                c = m.mean(0)
                C[j] = c / max(np.linalg.norm(c), 1e-12)
    return C, assign


class IVFIndex:
    """Inverted-file approximate search (the idea behind FAISS IndexIVFFlat).

    Train: cluster vectors into `nlist` cells with k-means. Search: compare the query with the
    centroids, then scan only the `nprobe` closest cells. Work ≈ nlist + N·nprobe/nlist instead of N.
    """

    def __init__(self, vectors: np.ndarray, nlist: int = 64, seed: int = 0):
        self.X = vectors.astype(np.float32)
        self.C, assign = kmeans(self.X, nlist, seed=seed)
        self.lists = [np.where(assign == j)[0] for j in range(nlist)]

    def search(self, q: np.ndarray, k: int = 5, nprobe: int = 4):
        q = q.reshape(-1)
        cells = np.argsort(-(self.C @ q))[:nprobe]
        cand = np.concatenate([self.lists[c] for c in cells])
        if len(cand) == 0:
            return []
        s = self.X[cand] @ q
        top = np.argsort(-s)[:k]
        return [(int(cand[i]), float(s[i])) for i in top]


# ---------------------------------------------------------------------------- fusion & metrics
def reciprocal_rank_fusion(rankings: list[list[int]], k: int = 60, weights=None) -> list[tuple[int, float]]:
    """RRF (Cormack et al., 2009): score(d) = Σ_lists w / (k + rank(d)). Needs no score calibration."""
    weights = weights or [1.0] * len(rankings)
    scores = defaultdict(float)
    for w, ranking in zip(weights, rankings):
        for rank, doc in enumerate(ranking, start=1):
            scores[doc] += w / (k + rank)
    return sorted(scores.items(), key=lambda x: -x[1])


def recall_at_k(retrieved: list, relevant: set, k: int) -> float:
    if not relevant:
        return float("nan")
    return len(set(retrieved[:k]) & relevant) / len(relevant)


def reciprocal_rank(retrieved: list, relevant: set) -> float:
    for i, d in enumerate(retrieved, start=1):
        if d in relevant:
            return 1.0 / i
    return 0.0


def ndcg_at_k(retrieved: list, relevant: set, k: int) -> float:
    dcg = sum(1 / math.log2(i + 1) for i, d in enumerate(retrieved[:k], start=1) if d in relevant)
    idcg = sum(1 / math.log2(i + 1) for i in range(1, min(len(relevant), k) + 1))
    return dcg / idcg if idcg else float("nan")
