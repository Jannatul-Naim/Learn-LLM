"""Chapter 15.5 — Which retriever finds the right passage? BM25 vs dense vs hybrid, two chunkings.

    python ch15_embeddings_search/01_retrieval_benchmark.py                                   # offline (hashing)
    python ch15_embeddings_search/01_retrieval_benchmark.py --embedder BAAI/bge-small-en-v1.5  # real embeddings
    python ch15_embeddings_search/01_retrieval_benchmark.py --embedder intfloat/multilingual-e5-small

Metrics on data/novamart_rag_eval.jsonl (answerable questions only):
  Recall@k  — is a relevant section among the top k?     MRR — 1/rank of the first relevant hit
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from llmbook.rag import Retriever, chunk_by_headings, chunk_fixed, load_markdown_dir
from llmbook.search import make_embedder, recall_at_k, reciprocal_rank
from llmbook.utils import DATA

ap = argparse.ArgumentParser()
ap.add_argument("--embedder", default="hashing")
ap.add_argument("--reranker", default=None, help="e.g. BAAI/bge-reranker-base")
ap.add_argument("--show_failures", action="store_true")
args = ap.parse_args()

docs = load_markdown_dir(DATA / "novamart_handbook")
evalset = [json.loads(l) for l in open(DATA / "novamart_rag_eval.jsonl")]
evalset = [e for e in evalset if e["relevant"]]
emb = make_embedder(args.embedder)
rr = None
if args.reranker:
    from llmbook.rag import CrossEncoderReranker
    rr = CrossEncoderReranker(args.reranker)

print(f"{len(evalset)} questions | embedder = {args.embedder}\n")
print(f"{'chunking':10s} {'retriever':10s} {'chunks':>6s} {'R@1':>6s} {'R@3':>6s} {'R@5':>6s} {'MRR':>6s}")
for cname, chunks in [("headings", chunk_by_headings(docs)), ("fixed-400", chunk_fixed(docs, 400, 80))]:
    for mode in ["bm25", "dense", "hybrid"] + (["hybrid+rr"] if rr else []):
        ret = Retriever(chunks, emb, mode.replace("+rr", ""), rr if "+rr" in mode else None)
        r1, r3, r5, mrr, fails = [], [], [], [], []
        for e in evalset:
            hits = ret.search(e["question"], k=10)
            # a fixed-size window counts for every section it overlaps; dedupe, keep rank order
            ids = list(dict.fromkeys(s for c, _ in hits for s in c.meta.get("sections", [c.id])))
            rel = set(e["relevant"])
            r1.append(recall_at_k(ids, rel, 1)); r3.append(recall_at_k(ids, rel, 3))
            r5.append(recall_at_k(ids, rel, 5)); mrr.append(reciprocal_rank(ids, rel))
            if ids[:1] != e["relevant"][:1]:
                fails.append((e["question"], e["relevant"][0], ids[:2]))
        print(f"{cname:10s} {mode:10s} {len(chunks):6d} {np.mean(r1):6.2f} {np.mean(r3):6.2f} "
              f"{np.mean(r5):6.2f} {np.mean(mrr):6.2f}")
        if args.show_failures and cname == "headings":
            for q, want, got in fails[:6]:
                print(f"      miss: {q!r}\n            want {want}  got {got}")
