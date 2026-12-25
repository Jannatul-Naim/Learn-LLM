"""Chapter 16.7 — RAG vs fine-tuning vs both, on the same golden questions.

Four systems:
  base            : Qwen2.5 instruct, no documents            (hallucinates policies)
  fine-tuned      : your Chapter 12 QLoRA adapter, no documents (right style, facts only if in training data)
  base + RAG      : handbook passages in the prompt            (facts from documents)
  fine-tuned + RAG: both                                        (style + grounded facts)

    python ch16_rag/04_rag_vs_finetuning.py --base "hf:Qwen/Qwen2.5-3B-Instruct" \
        --finetuned "hf:Qwen/Qwen2.5-3B-Instruct+outputs/qwen3b/adapter" --judge ollama:qwen2.5:7b
(Ollama works too: --base ollama:qwen2.5:3b --finetuned ollama:novamart-bot)
"""
import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from llmbook.llm import make_llm
from llmbook.rag import RAGPipeline, chunk_by_headings, is_refusal, load_markdown_dir
from llmbook.search import make_embedder

ap = argparse.ArgumentParser()
ap.add_argument("--base", required=True)
ap.add_argument("--finetuned", required=True)
ap.add_argument("--judge", required=True)
ap.add_argument("--embedder", default="BAAI/bge-small-en-v1.5")
args = ap.parse_args()

SYSTEM = "You are NovaMart's customer support assistant (an online shop in Bangladesh). Be brief."
gold = [json.loads(l) for l in open(ROOT / "data" / "novamart_rag_eval.jsonl") if l.strip()]
chunks = chunk_by_headings(load_markdown_dir(ROOT / "data" / "novamart_handbook"))
emb, judge = make_embedder(args.embedder), make_llm(args.judge)


def grade(q, ref, ans):
    if ref == "UNANSWERABLE":
        return float(is_refusal(ans))
    p = (f"Question: {q}\nReference: {ref}\nAnswer: {ans}\n"
         'Does the answer agree with the reference on the key facts? Reply JSON {"correct": 1 or 0}.')
    m = re.search(r'"correct"\s*:\s*(\d)', judge.chat([{"role": "user", "content": p}], temperature=0)["content"])
    return float(m.group(1)) if m else 0.0


results = {}
for name, spec in [("base", args.base), ("fine-tuned", args.finetuned)]:
    llm = make_llm(spec)
    rag = RAGPipeline(chunks, emb, llm, "hybrid", 4)
    plain = [llm.chat([{"role": "system", "content": SYSTEM}, {"role": "user", "content": g["question"]}],
                      temperature=0)["content"] for g in gold]
    with_rag = [rag.answer(g["question"])["answer"] for g in gold]
    results[name] = [grade(g["question"], g["answer"], a) for g, a in zip(gold, plain)]
    results[name + " + RAG"] = [grade(g["question"], g["answer"], a) for g, a in zip(gold, with_rag)]
    print(f"\nExample — {gold[8]['question']}\n  {name:12s}: {plain[8][:120]}\n  {name} + RAG: {with_rag[8][:120]}")

print(f"\n{'system':20s} {'score (answerable correct + unanswerable refused)':>50s}")
for k, v in results.items():
    print(f"{k:20s} {np.mean(v):50.2f}")
