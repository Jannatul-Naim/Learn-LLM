# LLMs from First Principles — companion code

Code for every chapter (1–21) of the book *LLMs from First Principles* (the PDF is in this folder too).
Tuned for an **NVIDIA GPU with 8–12 GB VRAM and 32 GB RAM**, on Windows or Linux.

## Setup (once) — details in the book's Appendix A

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      Linux/WSL: source .venv/bin/activate
# 1) PyTorch with CUDA: copy the command from https://pytorch.org/get-started/locally/
# 2) the rest:
pip install -r requirements.txt
# 3) check everything (GPU, bitsandbytes 4-bit, recommended config for your card):
python setup/check_env.py
```

**Always run scripts from this top folder**, e.g. `python ch05_attention/01_attention_step_by_step.py`.

## Map of the code

| Folder | Chapter | Run | Needs GPU? |
|---|---|---|---|
| `ch01_math_foundations/` | 1 Math | `01_float_formats.py` … `04_linear_algebra_intuition.py` | no |
| `ch02_language_modeling/` | 2 Language modeling | `bigram_model.py` | no |
| `ch03_tokenization/` | 3 BPE tokenizer | `train_bpe.py --vocab_size 1024` | no |
| `ch04_embeddings_positions/` | 4 RoPE | `rope_demo.py` | no |
| `ch05_attention/` | 5 Attention, MHA/GQA, KV cache, FlashAttention idea | `01_…` to `04_…` | no |
| `ch06_transformer/` | 6 Transformer block, params & FLOPs | `inspect_forward_pass.py`, `param_flops_calculator.py` | no |
| `ch07_train_gpt/` | 7 **Pre-train our GPT** | `train.py` then `sample.py` | recommended (~10 min) |
| `ch08_training_deep_dive/` | 8 AdamW, memory | `adamw_from_scratch.py`, `memory_calculator.py --gpu_gb 12` | no |
| `ch09_quantization_fundamentals/` | 9 Quantization basics | `01_quantization_basics.py` | no |
| `ch10_quantizing_llms/` | 10 NF4, our GPT, LLM.int8, **GPTQ**, real models | `01_…` to `04_…` (after ch07); `05_hf_quantization_benchmark.py` | 05 only |
| `ch11_lora_from_scratch/` | 11 **LoRA & QLoRA from scratch** | `finetune_lora_qlora.py --mode all` (after ch07) | no |
| `ch12_qlora_custom_dataset/` | 12 **QLoRA of Qwen2.5 on your data** | `prepare_data.py`, `train_qlora.py`, `evaluate.py`, `chat.py`, `app.py` | **yes** |
| `ch13_evaluation_deployment/` | 13 Merge, GGUF, Ollama | `merge_and_export.py`, `convert_to_gguf.py`, `Modelfile` | merge: no |
| `ch14_alignment_dpo/` | 14 **DPO** | `dpo_from_scratch.py` (after ch11); `train_dpo_trl.py` | TRL script: yes |
| `ch15_embeddings_search/` | 15 BM25, embeddings, ANN, InfoNCE | `01_retrieval_benchmark.py` … `04_finetune_sentence_transformer.py` | 04 only |
| `ch16_rag/` | 16 **RAG** | `01_rag_demo.py`, `02_evaluate_rag.py`, `03_advanced_retrieval.py`, `04_rag_vs_finetuning.py` | real LLM: yes |
| `ch17_agents/` | 17 **Agents**, structured output, MCP | `01_agent_demo.py` … `04_evaluate_agent.py` | real LLM: yes |
| `ch18_production/` | 18 **Production API** | `uvicorn ch18_production.app:app`, `load_test.py`, `injection_demo.py`, Dockerfile, compose, `serve_vllm.sh` | serving: yes |
| `llmbook/` | shared library | `model.py`, `bpe.py`, `quant.py`, `lora.py`, `search.py`, `rag.py`, `llm.py`, `agent.py`, `guardrails.py` | — |
| `tests/smoke_test_hf.py` | — | checks the Ch. 12–13 pipeline offline on a tiny model | no |
| `tests/test_api.py` | 18 | API tests + retrieval evaluation gate: `pytest -q tests/test_api.py` | no |
| `tests/mock_llm_server.py` | 18 | fake Ollama/OpenAI server for protocol tests | no |

## Recommended order on your PC

```bash
python ch03_tokenization/train_bpe.py
python ch07_train_gpt/train.py                 # GPU: 'default' preset; CPU: 'cpu' preset
python ch10_quantizing_llms/02_quantize_our_gpt.py
python ch10_quantizing_llms/04_gptq_from_scratch.py
python ch11_lora_from_scratch/finetune_lora_qlora.py --mode all
python ch14_alignment_dpo/dpo_from_scratch.py

# Real model on your GPU (pick the config for your card: 1.5b_quick / 3b_8gb / 7b_12gb)
python ch12_qlora_custom_dataset/prepare_data.py --config ch12_qlora_custom_dataset/configs/qwen2.5-3b_8gb.yaml
python ch12_qlora_custom_dataset/train_qlora.py  --config ch12_qlora_custom_dataset/configs/qwen2.5-3b_8gb.yaml
python ch12_qlora_custom_dataset/evaluate.py     --config ch12_qlora_custom_dataset/configs/qwen2.5-3b_8gb.yaml
python ch12_qlora_custom_dataset/chat.py         --config ch12_qlora_custom_dataset/configs/qwen2.5-3b_8gb.yaml
```

## Part IV with real models

Install Ollama (ollama.com), then `ollama pull qwen2.5:3b` and `ollama pull qwen2.5:7b`. Every Part IV script runs offline
by default (hashing embedder + stand-in LLM); add `--llm ollama:qwen2.5:7b --embedder BAAI/bge-small-en-v1.5` for real results:

```bash
python ch16_rag/02_evaluate_rag.py --llm ollama:qwen2.5:3b --embedder BAAI/bge-small-en-v1.5 --judge ollama:qwen2.5:7b
python ch17_agents/04_evaluate_agent.py --llm ollama:qwen2.5:7b --runs 3
LLM=ollama:qwen2.5:3b EMBEDDER=BAAI/bge-small-en-v1.5 uvicorn ch18_production.app:app --port 8080   # docs at /docs
```

## Your own dataset

Put a CSV (`question,answer`) or JSONL (`{"messages": [...]}`) in `data/`, point `data.raw_file` in your
Chapter 12 config at it, and edit `data.system_prompt`. See Chapter 12, Step 1.

## Data

* `data/tinyshakespeare.txt` — public-domain Shakespeare (Karpathy's char-rnn dataset)
* `data/novamart_support.csv` — 75 sample customer-support Q&A pairs for a fictional Bangladeshi shop
* `data/novamart_handbook/` — the shop's policy handbook (7 documents) for RAG
* `data/novamart_rag_eval.jsonl` — golden set: 36 questions with labelled sources (3 unanswerable)

Generated files go to `checkpoints/` (our GPT, tokenizer, adapters) and `outputs/` (Hugging Face runs).
