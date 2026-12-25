# Learn LLM — From First Principles

A structured, hands-on learning repository for understanding Large Language Models (LLMs), from the mathematics and Transformer internals to fine-tuning, quantization, RAG, agents, and production deployment.

The primary study reference is **_LLMs from First Principles: Transformers, Quantization, Fine-Tuning, RAG and Agents_** (December 2026 edition). This repository is intended to hold notes, implementations, experiments, and projects completed while working through the book.

> **Learning principle:** understand the idea, derive the important equations, implement it, run an experiment, and explain the result.

## Goals

By completing this roadmap, you should be able to:

- Explain the mathematics behind embeddings, attention, Transformers, and language-model training.
- Implement a byte-level BPE tokenizer and a small GPT-style model in PyTorch.
- Understand and experiment with RoPE, GQA, KV caching, RMSNorm, and SwiGLU.
- Compare model quantization methods and measure their memory/quality trade-offs.
- Implement LoRA and QLoRA and fine-tune a pretrained model on a suitable dataset.
- Build semantic search, hybrid search, and Retrieval-Augmented Generation (RAG) systems.
- Create tool-using agents and expose LLM functionality through an API.
- Evaluate, document, and deploy useful LLM applications.

## Learning roadmap

Work through the book in order. The chapter ranges below follow its five-part structure.

| Phase | Chapters | Topics | Expected outcome |
|---|---:|---|---|
| 1. Foundations | 1–8 | Linear algebra, probability, softmax, gradients, tokenization, embeddings, RoPE, attention, Transformer blocks, pre-training, optimization | A tokenizer and a small GPT trained from scratch |
| 2. Quantization | 9–10 | INT8, INT4, group-wise quantization, NF4, double quantization, LLM.int8(), GPTQ, GGUF | Quantization experiments with memory and quality comparisons |
| 3. Fine-tuning and alignment | 11–14 | LoRA, QLoRA, dataset preparation, evaluation, deployment, RLHF concepts, DPO | A fine-tuned model with a model card and evaluation results |
| 4. LLM applications | 15–18 | BM25, embeddings, vector indexes, hybrid retrieval, reranking, RAG, agents, MCP, APIs, production concerns | A documented RAG application, an agent, and a deployable API |
| 5. Career preparation | 19–22 | Portfolio projects, interview preparation, system design, job search, further reading | Public projects, technical write-ups, and interview preparation |

## Suggested weekly plan

The book proposes a 24-week plan at approximately 15–20 study hours per week. Treat this as a guide; adjust the pace to your available time.

| Weeks | Focus | Deliverable |
|---|---|---|
| 1–3 | Chapters 1–8: derive the math and train a GPT | `LLM-from-scratch` project and one original experiment |
| 4–5 | Chapters 9–10: quantization | Benchmark report explaining quantization trade-offs |
| 6–8 | Chapters 11–14: LoRA, QLoRA, and DPO | Fine-tuned model, model card, and evaluation table |
| 9–11 | Chapters 15–16: search and RAG | Domain RAG project with a golden evaluation set |
| 12–13 | Chapter 17: agents and MCP | Agent project with tool-use evaluation |
| 14–15 | Chapter 18: production engineering | API, Docker setup, tests, and load-test results |
| 16 | Chapter 19: portfolio | Clear READMEs, demos, and project write-ups |
| 17–24 | Chapters 20–21: interviews and job search | Interview practice, applications, and networking |

## Recommended study workflow

Repeat this loop for each topic:

1. **Read:** understand the intuition and terminology.
2. **Derive:** work through the important equations by hand.
3. **Implement:** write a small version yourself before relying on a library abstraction.
4. **Run:** execute the companion-code example or your implementation.
5. **Modify:** change one parameter or implementation detail and predict the result first.
6. **Measure:** record runtime, memory use, loss, quality, or retrieval metrics as appropriate.
7. **Explain:** write a short note in your own words, including what did not work.

Do not move on just because the code runs. You should be able to explain the tensor shapes, the purpose of each operation, and the result of at least one experiment.

## Prerequisites

The book is aimed at learners who:

- Know Python fundamentals.
- Have encountered vectors, matrices, and derivatives.
- Are willing to use PyTorch and work through mathematical derivations.

You do not need to master every mathematical topic in advance. Learn the required math alongside the chapter where it is used.

## Hardware and software

The book's examples target Windows or Linux systems with an NVIDIA GPU in the **8–12 GB VRAM** range and **32 GB system RAM**. The foundations and small-model exercises can also run on a CPU, although more slowly. Larger real-model experiments require a compatible GPU and may need smaller model/configuration choices.

Suggested environment:

- Python 3.11 or 3.12
- PyTorch with a compatible CUDA build when using an NVIDIA GPU
- Git
- The Python packages listed in the companion code archive's `requirements.txt`
- Ollama for the local-model exercises in Part IV (optional until needed)

### Set up the companion code

The PDF refers to a separate companion-code folder named `llm-book-code`. This README does **not** assume that the code archive is already present in this repository. Once you have obtained it, open a terminal in its root directory.

**Windows PowerShell**

```powershell
cd path\to\llm-book-code
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

Install the CUDA-enabled PyTorch build using the command recommended by the official PyTorch installation selector for your system. Then install the archive requirements and run its environment check:

```powershell
pip install -r requirements.txt
python setup/check_env.py
```

**Linux / Ubuntu / WSL2**

```bash
cd /path/to/llm-book-code
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install torch
pip install -r requirements.txt
python setup/check_env.py
```

On Windows, make sure you install the CUDA-enabled PyTorch build rather than accidentally installing a CPU-only build. On Linux, verify that the NVIDIA driver is available with `nvidia-smi` and that PyTorch can see CUDA.

### Useful checks

```bash
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA available:', torch.cuda.is_available())"
nvidia-smi
```

For live GPU-memory monitoring:

```bash
nvidia-smi -l 1
```

For the book's Part IV local-model examples, install Ollama when you reach that section. The book uses Qwen 2.5 models through Ollama; choose a model size that fits your available memory.

## Companion-code orientation

The book describes a shared `llmbook/` package containing reusable implementations. Its documented modules include:

| Module | Purpose |
|---|---|
| `llmbook/bpe.py` | Byte-level BPE tokenizer |
| `llmbook/model.py` | GPT components including RMSNorm, RoPE, GQA, SwiGLU, KV cache, and sampling |
| `llmbook/quant.py` | INT8/INT4, group quantization, NF4, and double quantization |
| `llmbook/lora.py` | LoRA and QLoRA components |
| `llmbook/search.py` | BM25, embedding, vector indexes, hybrid fusion, and retrieval metrics |
| `llmbook/rag.py` | Chunking, retrieval, reranking, and RAG pipeline |
| `llmbook/llm.py` | Common interface for local and hosted model backends |
| `llmbook/agent.py` | Python tools, agent loop, structured output, and guardrails |
| `llmbook/guardrails.py` | Input validation, prompt-injection detection, and PII redaction |

Run chapter scripts from the **root of the companion-code archive**, as shown in the book. For example:

```bash
python ch05_attention/01_attention_step_by_step.py
```

Actual script names and folders should be checked against the code archive you have; do not assume every example above exists in this learning-notes repository.

## Repository structure suggestion

Use a structure like this as you work through the material:

```text
learn-llm/
├── README.md
├── LLMs_from_First_Principles.pdf
├── notes/
│   ├── 01-foundations.md
│   ├── 02-quantization.md
│   ├── 03-fine-tuning-alignment.md
│   ├── 04-llm-applications.md
│   └── 05-career-preparation.md
├── implementations/
│   ├── tokenizer/
│   ├── attention/
│   ├── transformer/
│   ├── quantization/
│   ├── lora-qlora/
│   └── rag-agents/
├── experiments/
│   ├── results/
│   └── reports/
└── projects/
    ├── llm-from-scratch/
    ├── domain-rag-assistant/
    ├── tool-using-agent/
    └── production-llm-api/
```

This is a suggested organization for your learning work, not a claim about the official companion archive's directory layout.

## Progress tracker

- [ ] Read Chapters 1–2: math and next-token prediction
- [ ] Complete Chapter 3: implement BPE tokenization
- [ ] Complete Chapter 4: embeddings and positional information
- [ ] Complete Chapter 5: scaled dot-product attention, MHA, GQA, and KV cache
- [ ] Complete Chapters 6–8: build and train a GPT
- [ ] Complete Chapters 9–10: implement and benchmark quantization
- [ ] Complete Chapters 11–12: implement LoRA/QLoRA and fine-tune a model
- [ ] Complete Chapters 13–14: evaluate, deploy, and study DPO
- [ ] Complete Chapters 15–16: build and evaluate search/RAG
- [ ] Complete Chapter 17: build an agent with tools and MCP
- [ ] Complete Chapter 18: build and test a production API
- [ ] Complete Chapter 19: publish portfolio projects
- [ ] Complete Chapters 20–22: interview preparation and roadmap

## Portfolio projects

The book outlines five portfolio directions:

1. **LLM from scratch:** tokenizer, Transformer, training, and experiments.
2. **Domain assistant with RAG and fine-tuning:** a focused assistant evaluated on a domain-specific test set.
3. **Agent with real tools:** structured tool use, safety checks, and trajectory evaluation.
4. **Efficient fine-tuning study:** compare fine-tuning configurations and report the quality/resource trade-offs.
5. **Production hardening:** API, Docker, evaluation gate, load testing, and monitoring.

For every project, document the problem, architecture, setup, dataset, experiments, evaluation method, measured results, limitations, and a short demo.

## Troubleshooting notes

| Symptom | First things to check |
|---|---|
| `torch.cuda.is_available()` is `False` | Check the NVIDIA driver and install the correct CUDA-enabled PyTorch build. |
| CUDA out-of-memory | Reduce batch size and sequence length, enable gradient checkpointing, use a smaller model, and close other GPU-heavy applications. |
| `bitsandbytes` import or DLL error | Check the installed package and platform compatibility; the book suggests trying WSL2 if the issue persists. |
| Loss becomes `NaN` | Check precision settings, learning rate, and the dataset for invalid or empty examples. |
| Fine-tuned model ignores the expected format | Check that the training and inference chat templates match. |
| Generation does not stop | Check that EOS tokens are included correctly in training targets and generation settings. |

## Learning principles

- Measure results instead of relying on guesses.
- Investigate results that look unexpectedly good.
- Build an evaluation set before optimizing an application.
- Prefer a small, working, evaluated project over an unfinished large one.
- Record failed experiments and explain what they taught you.
- Publish clear technical explanations of what you build.

## Reference

- **Primary book:** _LLMs from First Principles: Transformers, Quantization, Fine-Tuning, RAG and Agents_, December 2026 edition.
- **Companion code:** `llm-book-code` (a separate archive referenced by the book).

The roadmap and topic descriptions in this README are based on the book. The repository layout and progress checklist are organizational suggestions for this learning project.
