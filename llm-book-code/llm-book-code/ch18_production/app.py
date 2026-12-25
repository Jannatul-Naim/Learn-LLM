"""Chapter 18 — A production-style API for the NovaMart assistant (FastAPI).

Endpoints
  GET  /health                 liveness + which models are loaded
  POST /v1/ask                 RAG answer with citations          {"question": "..."}
  POST /v1/ask/stream          same, streamed as server-sent events (low time-to-first-token)
  POST /v1/agent               tool-using agent                    {"message": "...", "confirm_actions": false}
  GET  /metrics                request counts, latency percentiles, cache hits, refusals

Configuration (environment variables or a .env file — see .env.example):
  LLM=ollama:qwen2.5:3b   EMBEDDER=BAAI/bge-small-en-v1.5   API_KEYS=key1,key2   RATE_LIMIT_PER_MIN=30

Run:   uvicorn ch18_production.app:app --port 8080          (from the top folder)
Docs:  http://localhost:8080/docs   (automatic OpenAPI page)
"""
from __future__ import annotations

import json
import logging
import os
import sys
import time
import uuid
from collections import OrderedDict, defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "ch17_agents"))

import numpy as np
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from llmbook.agent import Agent
from llmbook.guardrails import redact_pii, sanitize_document, validate_user_input
from llmbook.llm import make_llm
from llmbook.rag import RAGPipeline, build_prompt, chunk_by_headings, is_refusal, load_markdown_dir
from llmbook.search import make_embedder

# ------------------------------------------------------------------ settings
LLM_SPEC = os.getenv("LLM", "extractive")
EMBEDDER = os.getenv("EMBEDDER", "hashing")
API_KEYS = {k.strip() for k in os.getenv("API_KEYS", "dev-key").split(",") if k.strip()}
RATE_LIMIT = int(os.getenv("RATE_LIMIT_PER_MIN", "30"))
CACHE_SIZE = int(os.getenv("CACHE_SIZE", "256"))
DOCS_DIR = Path(os.getenv("DOCS_DIR", ROOT / "data" / "novamart_handbook"))

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("novamart")
STATE: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load models ONCE at startup (never per request)."""
    docs = load_markdown_dir(DOCS_DIR)
    chunks = chunk_by_headings(docs)
    for c in chunks:                                              # ingestion-time injection filter
        c.text, found = sanitize_document(c.text)
        if found:
            log.warning(json.dumps({"event": "injection_removed_from_doc", "chunk": c.id, "found": found}))
    llm = make_llm(LLM_SPEC)
    STATE["rag"] = RAGPipeline(chunks, make_embedder(EMBEDDER), llm, mode="hybrid", k=4)
    STATE["llm"] = llm
    from novamart_tools import ALL_TOOLS, SYSTEM, init_db
    init_db()
    STATE["agent_parts"] = (ALL_TOOLS, SYSTEM)
    STATE["cache"] = OrderedDict()
    STATE["metrics"] = {"requests": defaultdict(int), "latency": deque(maxlen=1000), "cache_hits": 0,
                        "refusals": 0, "blocked": 0}
    STATE["hits"] = defaultdict(deque)
    log.info(json.dumps({"event": "startup", "llm": llm.name, "embedder": EMBEDDER, "chunks": len(chunks)}))
    yield
    STATE.clear()


app = FastAPI(title="NovaMart Assistant API", version="1.0", lifespan=lifespan)


# ------------------------------------------------------------------ middleware: request id + structured logs
@app.middleware("http")
async def log_requests(request: Request, call_next):
    rid = request.headers.get("x-request-id", uuid.uuid4().hex[:12])
    t = time.perf_counter()
    response = await call_next(request)
    ms = (time.perf_counter() - t) * 1000
    response.headers["x-request-id"] = rid
    if "metrics" in STATE:
        STATE["metrics"]["requests"][request.url.path] += 1
        if request.url.path.startswith("/v1/"):
            STATE["metrics"]["latency"].append(ms)
    log.info(json.dumps({"rid": rid, "path": request.url.path, "status": response.status_code, "ms": round(ms, 1)}))
    return response


# ------------------------------------------------------------------ auth + rate limiting
def auth(x_api_key: str = Header(default="")):
    if x_api_key not in API_KEYS:
        raise HTTPException(401, "missing or invalid X-API-Key")
    window = STATE["hits"][x_api_key]
    now = time.time()
    while window and now - window[0] > 60:
        window.popleft()
    if len(window) >= RATE_LIMIT:
        raise HTTPException(429, f"rate limit: {RATE_LIMIT} requests per minute")
    window.append(now)
    return x_api_key


class AskIn(BaseModel):
    question: str = Field(..., examples=["Can I pay cash for a 35,000 taka TV?"])


class AskOut(BaseModel):
    answer: str
    sources: list[dict]
    refused: bool
    cached: bool
    latency_ms: float


class AgentIn(BaseModel):
    message: str
    confirm_actions: bool = False      # the client sets this after the user clicks "yes"


def check_input(text: str):
    ok, why = validate_user_input(text)
    if not ok:
        STATE["metrics"]["blocked"] += 1
        log.warning(json.dumps({"event": "input_blocked", "why": why, "text": redact_pii(text[:200])}))
        raise HTTPException(400, why)


# ------------------------------------------------------------------ endpoints
@app.get("/health")
def health():
    return {"status": "ok", "llm": STATE["llm"].name, "embedder": EMBEDDER}


@app.post("/v1/ask", response_model=AskOut)
def ask(body: AskIn, key: str = Depends(auth)):
    check_input(body.question)
    t = time.perf_counter()
    norm = " ".join(body.question.lower().split())
    cache = STATE["cache"]
    if norm in cache:                                             # exact-match LRU cache
        cache.move_to_end(norm)
        STATE["metrics"]["cache_hits"] += 1
        out, cached = cache[norm], True
    else:
        out, cached = STATE["rag"].answer(body.question), False
        cache[norm] = out
        if len(cache) > CACHE_SIZE:
            cache.popitem(last=False)
    refused = is_refusal(out["answer"])
    STATE["metrics"]["refusals"] += refused
    log.info(json.dumps({"event": "ask", "q": redact_pii(body.question), "refused": refused,
                         "sources": [s["id"] for s in out["sources"]], "cached": cached}))
    return AskOut(answer=out["answer"], sources=out["sources"], refused=refused, cached=cached,
                  latency_ms=round((time.perf_counter() - t) * 1000, 1))


@app.post("/v1/ask/stream")
def ask_stream(body: AskIn, key: str = Depends(auth)):
    check_input(body.question)
    rag = STATE["rag"]
    chunks = [c for c, _ in rag.retriever.search(body.question, rag.k)]
    messages = build_prompt(body.question, chunks)

    def events():
        yield f"event: sources\ndata: {json.dumps([{'n': i + 1, 'id': c.id} for i, c in enumerate(chunks)])}\n\n"
        for piece in rag.llm.stream(messages, temperature=0.0):
            yield f"data: {json.dumps(piece)}\n\n"
        yield "event: done\ndata: {}\n\n"
    return StreamingResponse(events(), media_type="text/event-stream")


@app.post("/v1/agent")
def agent_endpoint(body: AgentIn, key: str = Depends(auth)):
    check_input(body.message)
    tools, system = STATE["agent_parts"]
    llm = STATE["llm"]
    if llm.name == "extractive":
        from scripted_llm import ScriptedLLM                      # offline demo mode
        llm = ScriptedLLM()
    agent = Agent(llm, tools, system, max_steps=6, confirm=lambda name, args: body.confirm_actions, verbose=False)
    res = agent.run(body.message)
    return {"answer": res.answer, "steps": [{"tool": n, "args": a, "result": r} for n, a, r in res.steps],
            "needs_confirmation": any("not confirmed" in str(r) for _, _, r in res.steps)}


@app.get("/metrics")
def metrics():
    m = STATE["metrics"]
    lat = np.array(m["latency"]) if m["latency"] else np.array([0.0])
    n_ask = m["requests"].get("/v1/ask", 0)
    return {"requests": dict(m["requests"]), "latency_ms": {"p50": round(float(np.percentile(lat, 50)), 1),
            "p95": round(float(np.percentile(lat, 95)), 1)}, "cache_hit_rate": round(m["cache_hits"] / max(n_ask, 1), 3),
            "refusals": m["refusals"], "blocked_inputs": m["blocked"]}
