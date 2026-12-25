"""Tool-using agents from scratch (Chapter 17).

    @tool
    def get_order_status(order_id: str) -> dict:
        '''Look up an order. Args: order_id: like "NM-1001".'''

    agent = Agent(make_llm("ollama:qwen2.5:7b"), tools=[get_order_status, ...])
    result = agent.run("Where is my order NM-1001?")

Messages use one neutral format; llmbook.llm converts it for each backend:
  assistant: {"role": "assistant", "content": str, "tool_calls": [{"id", "name", "arguments"}]}
  tool     : {"role": "tool", "tool_call_id": str, "name": str, "content": str(JSON)}
"""
from __future__ import annotations

import inspect
import json
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from pydantic import ValidationError, create_model


@dataclass
class Tool:
    fn: Callable
    name: str
    description: str
    side_effect: bool
    model: Any                                  # pydantic model that validates the arguments

    def schema(self) -> dict:
        params = self.model.model_json_schema()
        params.pop("title", None)
        for p in params.get("properties", {}).values():
            p.pop("title", None)
        return {"type": "function",
                "function": {"name": self.name, "description": self.description, "parameters": params}}

    def __call__(self, **kwargs):
        args = self.model(**kwargs)             # raises ValidationError on bad arguments
        return self.fn(**args.model_dump())


def tool(fn=None, *, side_effect: bool = False):
    """Decorator: turn a typed, documented Python function into a Tool with a JSON schema."""
    def wrap(f):
        sig = inspect.signature(f)
        doc = inspect.getdoc(f) or ""
        arg_docs = dict(re.findall(r"^\s*(\w+):\s*(.+)$", doc.split("Args:")[-1], flags=re.M)) if "Args:" in doc else {}
        fields = {}
        from pydantic import Field
        for name, p in sig.parameters.items():
            ann = p.annotation if p.annotation is not inspect.Parameter.empty else str
            default = ... if p.default is inspect.Parameter.empty else p.default
            fields[name] = (ann, Field(default, description=arg_docs.get(name)))
        model = create_model(f"{f.__name__}_args", **fields)
        return Tool(f, f.__name__, doc.split("Args:")[0].strip(), side_effect, model)
    return wrap(fn) if fn else wrap


@dataclass
class AgentResult:
    answer: str
    steps: list = field(default_factory=list)       # [(tool_name, arguments, result_or_error)]
    messages: list = field(default_factory=list)
    seconds: float = 0.0


class Agent:
    def __init__(self, llm, tools: list[Tool], system: str = "", max_steps: int = 6,
                 confirm: Callable[[str, dict], bool] | None = None, max_tool_chars: int = 2000, verbose=True):
        self.llm, self.tools = llm, {t.name: t for t in tools}
        self.system, self.max_steps, self.max_tool_chars, self.verbose = system, max_steps, max_tool_chars, verbose
        self.confirm = confirm or (lambda name, args: False)     # default: side-effects are NOT allowed

    def _log(self, *a):
        if self.verbose:
            print(*a)

    def run(self, user_msg: str, history: list | None = None) -> AgentResult:
        t0 = time.time()
        msgs = ([{"role": "system", "content": self.system}] if self.system else []) + (history or [])
        msgs.append({"role": "user", "content": user_msg})
        schemas = [t.schema() for t in self.tools.values()]
        steps, n_calls = [], 0
        for step in range(self.max_steps):
            reply = self.llm.chat(msgs, tools=schemas, temperature=0.0)
            calls = reply.get("tool_calls") or []
            if not calls:                                        # the model answered: done
                msgs.append({"role": "assistant", "content": reply["content"]})
                return AgentResult(reply["content"], steps, msgs, time.time() - t0)
            for c in calls:
                n_calls += 1
                c.setdefault("id", f"call_{n_calls}")
            msgs.append({"role": "assistant", "content": reply.get("content", ""), "tool_calls": calls})
            for c in calls:
                result = self._execute(c["name"], c.get("arguments") or {})
                steps.append((c["name"], c.get("arguments"), result))
                content = json.dumps(result, ensure_ascii=False, default=str)[: self.max_tool_chars]
                msgs.append({"role": "tool", "tool_call_id": c["id"], "name": c["name"], "content": content})
        return AgentResult("Sorry, I couldn't finish this request. A human agent will follow up.",
                           steps, msgs, time.time() - t0)

    def _execute(self, name: str, args: dict) -> dict:
        """Guardrails live here: unknown tools, argument validation, confirmation, exceptions."""
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                return {"error": "arguments were not valid JSON"}
        t = self.tools.get(name)
        if t is None:
            self._log(f"  ✗ unknown tool {name}")
            return {"error": f"unknown tool '{name}'. Available: {list(self.tools)}"}
        if t.side_effect and not self.confirm(name, args):
            self._log(f"  ✗ {name}({args}) blocked: needs human confirmation")
            return {"error": "action not confirmed by the user; ask the user to confirm first"}
        try:
            out = t(**args)
            self._log(f"  → {name}({json.dumps(args, ensure_ascii=False)}) = {json.dumps(out, ensure_ascii=False, default=str)[:160]}")
            return out
        except ValidationError as e:
            self._log(f"  ✗ {name}: invalid arguments")
            return {"error": "invalid arguments", "details": e.errors(include_url=False)}
        except Exception as e:                                   # tool bugs must not crash the agent
            self._log(f"  ✗ {name} raised {type(e).__name__}: {e}")
            return {"error": f"{type(e).__name__}: {e}"}


# ---------------------------------------------------------------- structured output
def parse_json_reply(text: str) -> dict:
    """Extract the first JSON object from a model reply (handles ```json fences and chatter)."""
    m = re.search(r"\{.*\}", text, flags=re.S)
    if not m:
        raise ValueError("no JSON object in reply")
    return json.loads(m.group(0))


def structured_call(llm, prompt: str, schema_model, retries: int = 2) -> Any:
    """Ask for JSON matching a pydantic model; on failure, feed the validation error back and retry."""
    schema = json.dumps(schema_model.model_json_schema())
    msgs = [{"role": "system", "content": f"Reply with ONE JSON object that matches this JSON schema, nothing else:\n{schema}"},
            {"role": "user", "content": prompt}]
    last_err = None
    for attempt in range(retries + 1):
        reply = llm.chat(msgs, temperature=0.0)["content"]
        try:
            return schema_model.model_validate(parse_json_reply(reply)), attempt
        except (ValueError, ValidationError, json.JSONDecodeError) as e:
            last_err = e
            msgs += [{"role": "assistant", "content": reply},
                     {"role": "user", "content": f"That was invalid: {str(e)[:300]}. Reply with corrected JSON only."}]
    raise ValueError(f"no valid JSON after {retries + 1} attempts: {last_err}")
