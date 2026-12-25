"""One chat interface, several backends (Chapters 16-18).

    llm = make_llm("ollama:qwen2.5:3b")          # local Ollama server (easiest on your PC)
    llm = make_llm("hf:Qwen/Qwen2.5-3B-Instruct") # transformers, 4-bit, optional LoRA adapter
    llm = make_llm("openai:http://localhost:8000/v1|Qwen/Qwen2.5-3B-Instruct")  # vLLM / llama.cpp server
    llm = make_llm("extractive")                  # offline fallback: no model, for tests

    reply = llm.chat([{"role": "user", "content": "Hi"}], tools=None)
    reply -> {"content": str, "tool_calls": [{"name": str, "arguments": dict}, ...]}
"""
from __future__ import annotations

import json
import re

from .search import tokenize


def to_ollama(messages):
    out = []
    for m in messages:
        m2 = {"role": m["role"], "content": m.get("content") or ""}
        if m.get("tool_calls"):
            m2["tool_calls"] = [{"function": {"name": c["name"], "arguments": c.get("arguments") or {}}}
                                for c in m["tool_calls"]]
        if m["role"] == "tool":
            m2["tool_name"] = m.get("name", "")
        out.append(m2)
    return out


def to_openai(messages):
    out = []
    for m in messages:
        m2 = {"role": m["role"], "content": m.get("content") or ""}
        if m.get("tool_calls"):
            m2["tool_calls"] = [{"id": c["id"], "type": "function",
                                 "function": {"name": c["name"], "arguments": json.dumps(c.get("arguments") or {})}}
                                for c in m["tool_calls"]]
        if m["role"] == "tool":
            m2["tool_call_id"] = m["tool_call_id"]
        out.append(m2)
    return out


def to_hf(messages):
    """Format understood by Hugging Face chat templates with tool support (Qwen2.5, Llama 3.1+)."""
    out = []
    for m in messages:
        m2 = {"role": m["role"], "content": m.get("content") or ""}
        if m.get("tool_calls"):
            m2["tool_calls"] = [{"type": "function", "function": {"name": c["name"], "arguments": c.get("arguments") or {}}}
                                for c in m["tool_calls"]]
        if m["role"] == "tool":
            m2["name"] = m.get("name", "")
        out.append(m2)
    return out


class LLM:
    name = "base"

    def chat(self, messages, tools=None, temperature: float = 0.2, max_tokens: int = 512) -> dict:
        raise NotImplementedError

    def stream(self, messages, temperature: float = 0.2, max_tokens: int = 512):
        """Yield text pieces as they are generated. Default: one piece (backends override)."""
        yield self.chat(messages, temperature=temperature, max_tokens=max_tokens)["content"]


# --------------------------------------------------------------------------- Ollama
class OllamaLLM(LLM):
    """Talks to `ollama serve` (http://localhost:11434). Install Ollama, then: ollama pull qwen2.5:3b"""

    def __init__(self, model: str = "qwen2.5:3b", host: str | None = None, timeout: float = 120):
        import os
        import httpx
        host = host or os.getenv("OLLAMA_HOST", "http://localhost:11434")
        if not host.startswith("http"):
            host = "http://" + host
        self.model, self.name = model, f"ollama:{model}"
        self.client = httpx.Client(base_url=host, timeout=timeout)

    def chat(self, messages, tools=None, temperature=0.2, max_tokens=512):
        body = {"model": self.model, "messages": to_ollama(messages), "stream": False,
                "options": {"temperature": temperature, "num_predict": max_tokens}}
        if tools:
            body["tools"] = tools
        r = self.client.post("/api/chat", json=body)
        r.raise_for_status()
        msg = r.json()["message"]
        calls = [{"name": c["function"]["name"], "arguments": c["function"].get("arguments") or {}}
                 for c in msg.get("tool_calls") or []]
        return {"content": msg.get("content", ""), "tool_calls": calls}

    def stream(self, messages, temperature=0.2, max_tokens=512):
        body = {"model": self.model, "messages": to_ollama(messages), "stream": True,
                "options": {"temperature": temperature, "num_predict": max_tokens}}
        with self.client.stream("POST", "/api/chat", json=body) as r:
            r.raise_for_status()
            for line in r.iter_lines():                     # one JSON object per line
                if line:
                    piece = json.loads(line).get("message", {}).get("content", "")
                    if piece:
                        yield piece


# --------------------------------------------------------------------------- OpenAI-compatible
class OpenAICompatibleLLM(LLM):
    """Any server speaking the OpenAI chat API: vLLM, llama.cpp server, LM Studio, TGI, cloud APIs."""

    def __init__(self, base_url: str, model: str, api_key: str = "not-needed", timeout: float = 120):
        import httpx
        self.model, self.name = model, f"openai:{model}"
        self.client = httpx.Client(base_url=base_url.rstrip("/"), timeout=timeout,
                                   headers={"Authorization": f"Bearer {api_key}"})

    def chat(self, messages, tools=None, temperature=0.2, max_tokens=512):
        body = {"model": self.model, "messages": to_openai(messages), "temperature": temperature, "max_tokens": max_tokens}
        if tools:
            body["tools"] = tools
        r = self.client.post("/chat/completions", json=body)
        r.raise_for_status()
        msg = r.json()["choices"][0]["message"]
        calls = []
        for c in msg.get("tool_calls") or []:
            args = c["function"].get("arguments") or "{}"
            calls.append({"name": c["function"]["name"], "arguments": json.loads(args) if isinstance(args, str) else args})
        return {"content": msg.get("content") or "", "tool_calls": calls}

    def stream(self, messages, temperature=0.2, max_tokens=512):
        body = {"model": self.model, "messages": to_openai(messages), "temperature": temperature,
                "max_tokens": max_tokens, "stream": True}
        with self.client.stream("POST", "/chat/completions", json=body) as r:
            r.raise_for_status()
            for line in r.iter_lines():                     # server-sent events: "data: {...}"
                if line.startswith("data: ") and line != "data: [DONE]":
                    delta = json.loads(line[6:])["choices"][0].get("delta", {}).get("content")
                    if delta:
                        yield delta


# --------------------------------------------------------------------------- Hugging Face
class HFLLM(LLM):
    """transformers model on your GPU (4-bit NF4 by default), optionally with a Chapter-12 LoRA adapter.
    Tool calling uses the model's chat template (Qwen2.5 supports tools) and parses <tool_call> blocks."""

    def __init__(self, model_name: str, adapter: str | None = None, load_in_4bit: bool = True):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        self.name = f"hf:{model_name}" + (f"+{adapter}" if adapter else "")
        self.tok = AutoTokenizer.from_pretrained(adapter or model_name)
        q = None
        if load_in_4bit and torch.cuda.is_available():
            dt = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                   bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dt)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, quantization_config=q, device_map="auto" if torch.cuda.is_available() else None)
        if adapter:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, adapter)
        self.model.eval()

    def chat(self, messages, tools=None, temperature=0.2, max_tokens=512):
        import torch
        prompt = self.tok.apply_chat_template(to_hf(messages), tools=tools, tokenize=False, add_generation_prompt=True)
        ids = self.tok(prompt, return_tensors="pt").to(self.model.device)
        kw = dict(max_new_tokens=max_tokens, pad_token_id=self.tok.eos_token_id)
        kw.update(dict(do_sample=True, temperature=temperature, top_p=0.9) if temperature > 0 else dict(do_sample=False))
        with torch.no_grad():
            out = self.model.generate(**ids, **kw)
        text = self.tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        calls = []
        for block in re.findall(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", text, flags=re.S):
            try:
                d = json.loads(block)
                calls.append({"name": d["name"], "arguments": d.get("arguments", {})})
            except (json.JSONDecodeError, KeyError):
                pass
        content = re.sub(r"<tool_call>.*?</tool_call>", "", text, flags=re.S).strip()
        return {"content": content, "tool_calls": calls}


# --------------------------------------------------------------------------- offline fallback
class ExtractiveLLM(LLM):
    """No neural network: answers by copying the source sentence that best overlaps the question.
    It reads the numbered [n] sources from the prompt. Used for tests and offline demos only."""

    name = "extractive"

    def __init__(self, min_overlap: int = 1):
        self.min_overlap = min_overlap

    def chat(self, messages, tools=None, temperature=0.0, max_tokens=512):
        prompt = messages[-1]["content"]
        q = prompt.split("Question:")[-1]
        qtok = set(tokenize(q))
        best = (0, None, None)
        for n, src in re.findall(r"\[(\d+)\][^\n]*\n(.*?)(?=\n\[\d+\]|\nQuestion:|\Z)", prompt, flags=re.S):
            for sent in re.split(r"(?<=[.!?])\s+", src.strip()):
                score = len(qtok & set(tokenize(sent)))
                if score > best[0]:
                    best = (score, sent.strip(), n)
        if best[0] < self.min_overlap:
            return {"content": "I don't know based on the provided documents.", "tool_calls": []}
        return {"content": f"{best[1]} [{best[2]}]", "tool_calls": []}


def make_llm(spec: str | None) -> LLM:
    spec = spec or "extractive"
    if spec == "extractive":
        return ExtractiveLLM()
    kind, _, rest = spec.partition(":")
    if kind == "ollama":
        return OllamaLLM(rest or "qwen2.5:3b")
    if kind == "hf":
        model, _, adapter = rest.partition("+")
        return HFLLM(model, adapter or None)
    if kind == "openai":
        url, _, model = rest.partition("|")
        return OpenAICompatibleLLM(url, model)
    raise ValueError(f"unknown LLM spec {spec!r}")
