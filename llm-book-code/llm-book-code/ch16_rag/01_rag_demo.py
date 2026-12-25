"""Chapter 16 — Ask the NovaMart handbook a question and see every step of RAG.

    python ch16_rag/01_rag_demo.py --question "Can I pay cash for a 35,000 taka TV?"                  # offline
    python ch16_rag/01_rag_demo.py --llm ollama:qwen2.5:3b --embedder BAAI/bge-small-en-v1.5 --show_prompt
    python ch16_rag/01_rag_demo.py --llm "hf:Qwen/Qwen2.5-3B-Instruct+outputs/qwen3b/adapter"         # your Ch.12 model
    python ch16_rag/01_rag_demo.py --llm ollama:qwen2.5:3b --interactive
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from llmbook.llm import make_llm
from llmbook.rag import RAGPipeline, build_prompt, chunk_by_headings, load_markdown_dir
from llmbook.search import make_embedder
from llmbook.utils import DATA

ap = argparse.ArgumentParser()
ap.add_argument("--question", default="Can I pay cash for a 35,000 taka TV?")
ap.add_argument("--llm", default="extractive")
ap.add_argument("--embedder", default="hashing")
ap.add_argument("--mode", default="hybrid", choices=["bm25", "dense", "hybrid"])
ap.add_argument("--k", type=int, default=4)
ap.add_argument("--show_prompt", action="store_true")
ap.add_argument("--interactive", action="store_true")
args = ap.parse_args()

chunks = chunk_by_headings(load_markdown_dir(DATA / "novamart_handbook"))
rag = RAGPipeline(chunks, make_embedder(args.embedder), make_llm(args.llm), mode=args.mode, k=args.k)
print(f"Indexed {len(chunks)} chunks | retriever={args.mode} | embedder={args.embedder} | llm={rag.llm.name}")


def ask(q):
    t = time.perf_counter()
    hits = rag.retriever.search(q, args.k)
    t_ret = time.perf_counter() - t
    print(f"\nQ: {q}\n\nRetrieved ({t_ret * 1000:.1f} ms):")
    for n, (c, s) in enumerate(hits, 1):
        print(f"  [{n}] {c.id:45s} score {s:.4f}")
    if args.show_prompt:
        msgs = build_prompt(q, [c for c, _ in hits])
        print("\n--- prompt sent to the LLM ---\n" + msgs[0]["content"] + "\n\n" + msgs[1]["content"] + "\n---")
    t = time.perf_counter()
    out = rag.answer(q)
    print(f"\nA ({time.perf_counter() - t:.2f} s): {out['answer']}")
    print("Cited:", ", ".join(s["id"] for s in out["sources"]) or "(none)")


if args.interactive:
    while True:
        q = input("\nYour question (empty to quit): ").strip()
        if not q:
            break
        ask(q)
else:
    ask(args.question)
