#!/usr/bin/env bash
# Serve your model with vLLM (Linux or WSL2, NVIDIA GPU). OpenAI-compatible API on :8000.
# Then point the app at it:  LLM="openai:http://localhost:8000/v1|novamart" uvicorn ch18_production.app:app
#
# Option A: base model + your Chapter-12 LoRA adapter, served WITHOUT merging (many adapters, one base)
vllm serve Qwen/Qwen2.5-3B-Instruct \
  --enable-lora --lora-modules novamart=outputs/qwen3b/adapter --max-lora-rank 16 \
  --max-model-len 4096 --gpu-memory-utilization 0.85 \
  --enable-auto-tool-choice --tool-call-parser hermes
# Option B (7B on 12 GB): a 4-bit AWQ/GPTQ checkpoint, e.g. Qwen/Qwen2.5-7B-Instruct-AWQ
# vllm serve Qwen/Qwen2.5-7B-Instruct-AWQ --max-model-len 4096 --gpu-memory-utilization 0.90
