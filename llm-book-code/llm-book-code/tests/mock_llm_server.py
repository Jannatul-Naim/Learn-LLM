"""A mock LLM server that speaks BOTH the Ollama (/api/chat) and OpenAI (/v1/chat/completions) protocols.

It validates the exact message formats each API expects, so tests catch protocol bugs without a GPU.
    uvicorn tests.mock_llm_server:app --port 11434
"""
import json
import re

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse

app = FastAPI()


def decide(messages, tools):
    user = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")
    tool_msgs = [m for m in messages if m["role"] == "tool"]
    if '"correct"' in user:
        return {"content": '{"correct": 1, "faithful": 1}'}
    if "different ways" in user or "different questions" in user:
        return {"content": "first rewrite\nsecond rewrite\nthird rewrite"}
    if tools and not tool_msgs and (m := re.search(r"NM-\d{4}", user)):
        return {"tool": ("get_order", {"order_id": m.group(0)})}
    if tool_msgs:
        return {"content": f"Mock summary of tool result: {tool_msgs[-1]['content'][:60]}"}
    if "Sources:" in user:
        return {"content": "Mock grounded answer [1]."}
    return {"content": "Mock answer."}


@app.post("/api/chat")
async def ollama_chat(req: Request):
    body = await req.json()
    for m in body["messages"]:
        for c in m.get("tool_calls", []):
            if not isinstance(c["function"]["arguments"], dict):
                raise HTTPException(400, "ollama expects arguments as an object")
    d = decide(body["messages"], body.get("tools"))
    if body.get("stream"):                                   # newline-delimited JSON chunks
        words = d.get("content", "").split(" ")
        lines = (json.dumps({"message": {"role": "assistant", "content": w + " "}, "done": False}) + "\n" for w in words)
        return StreamingResponse(lines, media_type="application/x-ndjson")
    msg = {"role": "assistant", "content": d.get("content", "")}
    if "tool" in d:
        msg["tool_calls"] = [{"function": {"name": d["tool"][0], "arguments": d["tool"][1]}}]
    return {"model": body["model"], "message": msg, "done": True}


@app.post("/v1/chat/completions")
async def openai_chat(req: Request):
    body = await req.json()
    ids = set()
    for m in body["messages"]:
        for c in m.get("tool_calls", []):
            ids.add(c["id"])
            if not isinstance(c["function"]["arguments"], str):
                raise HTTPException(400, "openai expects arguments as a JSON string")
        if m["role"] == "tool" and m.get("tool_call_id") not in ids:
            raise HTTPException(400, "tool message must reference a previous tool_call id")
    d = decide(body["messages"], body.get("tools"))
    if body.get("stream"):                                   # server-sent events
        words = (d.get("content") or "").split(" ")
        ev = [f"data: {json.dumps({'choices': [{'delta': {'content': w + ' '}}]})}\n\n" for w in words] + ["data: [DONE]\n\n"]
        return StreamingResponse(iter(ev), media_type="text/event-stream")
    msg = {"role": "assistant", "content": d.get("content")}
    if "tool" in d:
        msg["tool_calls"] = [{"id": "call_abc", "type": "function",
                              "function": {"name": d["tool"][0], "arguments": json.dumps(d["tool"][1])}}]
    return {"choices": [{"index": 0, "message": msg, "finish_reason": "stop"}]}
