"""Chapter 16.6 — Evaluate a RAG system end to end on the golden set.

Measures, per question:
  retrieval   : hit@k (a relevant section was retrieved)
  citation    : the answer cites at least one relevant section
  refusal     : unanswerable questions -> "I don't know"; answerable ones are NOT refused
  correctness : LLM judge (if --judge) comparing with the reference answer, else token-F1
  faithfulness: LLM judge: is every claim supported by the retrieved sources?

    python ch16_rag/02_evaluate_rag.py                                                   # offline baseline
    python ch16_rag/02_evaluate_rag.py --llm ollama:qwen2.5:3b --embedder BAAI/bge-small-en-v1.5 --judge ollama:qwen2.5:7b
Writes outputs/rag_eval/<run>.csv and prints a summary.
"""
import argparse
import csv
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from llmbook.llm import make_llm
from llmbook.rag import RAGPipeline, chunk_by_headings, is_refusal, load_markdown_dir
from llmbook.search import make_embedder, tokenize

JUDGE_PROMPT = """You are grading a customer-support answer.
Question: {q}
Reference answer: {ref}
Retrieved sources:
{sources}
Candidate answer: {ans}

Return JSON only: {{"correct": 1 or 0, "faithful": 1 or 0}}
correct = the candidate agrees with the reference on the key facts.
faithful = every factual claim in the candidate is supported by the retrieved sources."""


def token_f1(a, b):
    a, b = tokenize(a), tokenize(b)
    common = len(set(a) & set(b))
    if not a or not b or not common:
        return 0.0
    p, r = common / len(set(a)), common / len(set(b))
    return 2 * p * r / (p + r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", default="extractive")
    ap.add_argument("--embedder", default="hashing")
    ap.add_argument("--mode", default="hybrid")
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--judge", default=None, help="LLM spec for judging, e.g. ollama:qwen2.5:7b")
    ap.add_argument("--run_name", default=None)
    args = ap.parse_args()

    chunks = chunk_by_headings(load_markdown_dir(ROOT / "data" / "novamart_handbook"))
    rag = RAGPipeline(chunks, make_embedder(args.embedder), make_llm(args.llm), args.mode, args.k)
    judge = make_llm(args.judge) if args.judge else None
    by_id = {c.id: c for c in chunks}
    gold = [json.loads(l) for l in open(ROOT / "data" / "novamart_rag_eval.jsonl") if l.strip()]

    rows = []
    for g in gold:
        out = rag.answer(g["question"])
        rel, answerable = set(g["relevant"]), bool(g["relevant"])
        refused = is_refusal(out["answer"])
        row = {"question": g["question"], "answer": out["answer"], "reference": g["answer"],
               "answerable": answerable, "refused": refused,
               "hit@k": (bool(rel & set(out["retrieved"])) if answerable else None),
               "cites_relevant": (bool(rel & {s["id"] for s in out["sources"]}) if answerable else None)}
        if answerable and judge:
            srcs = "\n".join(f"- {by_id[i].text}" for i in out["retrieved"])
            raw = judge.chat([{"role": "user", "content": JUDGE_PROMPT.format(
                q=g["question"], ref=g["answer"], sources=srcs, ans=out["answer"])}], temperature=0)["content"]
            m = re.search(r"\{.*\}", raw, re.S)
            try:
                j = json.loads(m.group(0)) if m else {}
            except json.JSONDecodeError:
                j = {}
            row["correct"], row["faithful"] = j.get("correct"), j.get("faithful")
        elif answerable:
            row["correct"] = round(token_f1(out["answer"], g["answer"]), 3)     # proxy without a judge
        rows.append(row)

    ans = [r for r in rows if r["answerable"]]
    una = [r for r in rows if not r["answerable"]]
    mean = lambda xs: float(np.mean([x for x in xs if x is not None])) if any(x is not None for x in xs) else float("nan")
    summary = {
        "llm": rag.llm.name, "embedder": args.embedder, "retriever": args.mode,
        "retrieval hit@k": mean([r["hit@k"] for r in ans]),
        "cites a relevant source": mean([r["cites_relevant"] for r in ans]),
        "answerable but refused": mean([r["refused"] for r in ans]),
        "unanswerable correctly refused": mean([r["refused"] for r in una]),
        ("correct (judge)" if judge else "token-F1 vs reference (proxy)"): mean([r.get("correct") for r in ans]),
    }
    if judge:
        summary["faithful (judge)"] = mean([r.get("faithful") for r in ans])

    run = args.run_name or f"{args.llm}_{args.embedder}_{args.mode}".replace("/", "-").replace(":", "-")
    out_dir = ROOT / "outputs" / "rag_eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / f"{run}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) + ["faithful"], extrasaction="ignore")
        w.writeheader(); w.writerows(rows)
    print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in summary.items()}, indent=2))
    print(f"\nPer-question results: {out_dir / (run + '.csv')}")
    for r in una:
        print(f"  unanswerable: {r['question']!r} -> {r['answer'][:90]!r}")


if __name__ == "__main__":
    main()
