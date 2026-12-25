"""Chapter 16.5 — Advanced retrieval: multi-query rewriting, HyDE and cross-encoder reranking.

  multi-query : the LLM rewrites the question 3 ways; retrieve for each; fuse with RRF
  HyDE        : the LLM writes a HYPOTHETICAL answer; we embed that (answers look like documents)
  rerank      : retrieve 20 candidates, re-score them with a cross-encoder, keep the top k

    python ch16_rag/03_advanced_retrieval.py --llm ollama:qwen2.5:3b --embedder BAAI/bge-small-en-v1.5 \
        --reranker BAAI/bge-reranker-base
Reports hit@1 / hit@3 / MRR on the golden set for each technique. Needs an LLM for multi-query and HyDE.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from llmbook.llm import make_llm
from llmbook.rag import CrossEncoderReranker, Retriever, chunk_by_headings, load_markdown_dir
from llmbook.search import make_embedder, recall_at_k, reciprocal_rank, reciprocal_rank_fusion

ap = argparse.ArgumentParser()
ap.add_argument("--llm", required=True)
ap.add_argument("--embedder", default="BAAI/bge-small-en-v1.5")
ap.add_argument("--reranker", default=None)
args = ap.parse_args()

chunks = chunk_by_headings(load_markdown_dir(ROOT / "data" / "novamart_handbook"))
llm, emb = make_llm(args.llm), make_embedder(args.embedder)
ret = Retriever(chunks, emb, "hybrid")
rr = CrossEncoderReranker(args.reranker) if args.reranker else None
gold = [g for g in (json.loads(l) for l in open(ROOT / "data" / "novamart_rag_eval.jsonl")) if g["relevant"]]
idx = {c.id: i for i, c in enumerate(chunks)}


def rewrite(q):
    msg = ("Rewrite this customer question in 3 different ways using different words, "
           f"one per line, no numbering:\n{q}")
    lines = [l.strip("-*0123456789. ").strip() for l in llm.chat([{"role": "user", "content": msg}], temperature=0.7)["content"].splitlines()]
    return [q] + [l for l in lines if l][:3]


def hyde(q):
    msg = f"Write a short passage from an online shop's policy handbook that answers: {q}"
    return llm.chat([{"role": "user", "content": msg}], temperature=0.3)["content"]


def ids_of(hits):
    return [c.id for c, _ in hits]


techniques = {
    "baseline hybrid": lambda q: ids_of(ret.search(q, 10)),
    "multi-query + RRF": lambda q: [chunks[i].id for i, _ in reciprocal_rank_fusion(
        [[idx[c.id] for c, _ in ret.search(v, 10)] for v in rewrite(q)])][:10],
    "HyDE (dense)": lambda q: [chunks[i].id for i, _ in ret.index.search(emb.encode([hyde(q)])[0], 10)],
}
if rr:
    techniques["hybrid + rerank"] = lambda q: ids_of(rr.rerank(q, ret.search(q, 20)))[:10]

print(f"{'technique':20s} {'hit@1':>6s} {'hit@3':>6s} {'MRR':>6s}")
for name, fn in techniques.items():
    r1, r3, mrr = [], [], []
    for g in gold:
        got, rel = fn(g["question"]), set(g["relevant"])
        r1.append(recall_at_k(got, rel, 1)); r3.append(recall_at_k(got, rel, 3)); mrr.append(reciprocal_rank(got, rel))
    print(f"{name:20s} {np.mean(r1):6.2f} {np.mean(r3):6.2f} {np.mean(mrr):6.2f}")
print("\nEach LLM call adds latency and cost: use these only where they measurably help.")
