"""Chapter 15.6 — Fine-tune a PRETRAINED embedding model on your domain (run on your PC).

Industry recipe:
  1. Synthetic queries: an LLM writes 3 realistic customer questions for every handbook section
     -> (question, section) training pairs. (Skipped if --pairs is given.)
  2. Fine-tune with MultipleNegativesRankingLoss = the InfoNCE loss of 03_train_embedder_infonce.py.
  3. Evaluate on the golden set (data/novamart_rag_eval.jsonl) before and after.

    ollama pull qwen2.5:3b        # for step 1
    python ch15_embeddings_search/04_finetune_sentence_transformer.py --base_model BAAI/bge-small-en-v1.5
    python ch15_embeddings_search/04_finetune_sentence_transformer.py --pairs my_pairs.jsonl   # your own pairs

Output: outputs/embedder-finetuned (use it with --embedder outputs/embedder-finetuned in Ch. 15-16 scripts)
"""
import argparse
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from datasets import Dataset
from sentence_transformers import SentenceTransformer, SentenceTransformerTrainer, SentenceTransformerTrainingArguments
from sentence_transformers.sentence_transformer.evaluation import InformationRetrievalEvaluator
from sentence_transformers.sentence_transformer.losses import MultipleNegativesRankingLoss

from llmbook.llm import make_llm
from llmbook.rag import chunk_by_headings, load_markdown_dir

ap = argparse.ArgumentParser()
ap.add_argument("--base_model", default="BAAI/bge-small-en-v1.5")
ap.add_argument("--llm", default="ollama:qwen2.5:3b", help="LLM that writes synthetic questions")
ap.add_argument("--pairs", help="jsonl with {'query':..., 'passage':...}; skips generation")
ap.add_argument("--questions_per_chunk", type=int, default=3)
ap.add_argument("--epochs", type=int, default=3)
ap.add_argument("--out", default=str(ROOT / "outputs" / "embedder-finetuned"))
args = ap.parse_args()

chunks = chunk_by_headings(load_markdown_dir(ROOT / "data" / "novamart_handbook"))
passages = {c.id: c.for_embedding() for c in chunks}

# ---------------------------------------------------------------- 1. training pairs
pairs_path = Path(args.pairs) if args.pairs else ROOT / "outputs" / "synthetic_pairs.jsonl"
if not args.pairs:
    llm = make_llm(args.llm)
    pairs = []
    for c in chunks:
        prompt = (f"Here is a section of an online shop's policy handbook:\n\n{c.for_embedding()}\n\n"
                  f"Write {args.questions_per_chunk} different questions a real customer might type that this "
                  "section answers. Use casual language and different words than the text. One per line, no numbering.")
        reply = llm.chat([{"role": "user", "content": prompt}], temperature=0.8)["content"]
        qs = [re.sub(r"^\s*[\d\-\.\)\*]+\s*", "", l).strip() for l in reply.splitlines() if l.strip()]
        pairs += [{"query": q, "passage": c.for_embedding(), "id": c.id} for q in qs[:args.questions_per_chunk]]
        print(f"{c.id}: {qs[:args.questions_per_chunk]}")
    pairs_path.parent.mkdir(parents=True, exist_ok=True)
    pairs_path.write_text("\n".join(json.dumps(p, ensure_ascii=False) for p in pairs), encoding="utf-8")
pairs = [json.loads(l) for l in open(pairs_path, encoding="utf-8") if l.strip()]
random.Random(0).shuffle(pairs)
print(f"{len(pairs)} training pairs")

# ---------------------------------------------------------------- 2. evaluator on the golden set
gold = [json.loads(l) for l in open(ROOT / "data" / "novamart_rag_eval.jsonl") if l.strip()]
gold = [g for g in gold if g["relevant"]]
evaluator = InformationRetrievalEvaluator(
    queries={str(i): g["question"] for i, g in enumerate(gold)},
    corpus=passages,
    relevant_docs={str(i): set(g["relevant"]) for i, g in enumerate(gold)},
    accuracy_at_k=[1, 3, 5], mrr_at_k=[10], name="novamart")

model = SentenceTransformer(args.base_model)
before = evaluator(model)
print("BEFORE:", {k: round(v, 3) for k, v in before.items() if "accuracy" in k or "mrr" in k})

# ---------------------------------------------------------------- 3. fine-tune with in-batch negatives
train_ds = Dataset.from_list([{"anchor": p["query"], "positive": p["passage"]} for p in pairs])
targs = SentenceTransformerTrainingArguments(
    output_dir=args.out, num_train_epochs=args.epochs, per_device_train_batch_size=32,
    learning_rate=2e-5, warmup_steps=0.1, logging_steps=10, save_strategy="no", report_to="none")
trainer = SentenceTransformerTrainer(model=model, args=targs, train_dataset=train_ds,
                                     loss=MultipleNegativesRankingLoss(model))
trainer.train()
after = evaluator(model)
print("AFTER: ", {k: round(v, 3) for k, v in after.items() if "accuracy" in k or "mrr" in k})
model.save(args.out)
print(f"saved to {args.out}")
print("Warning: the golden set is small; also check that synthetic questions don't copy the golden questions.")
