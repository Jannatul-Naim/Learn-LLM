"""A FAKE 'LLM' with hand-written rules, so the agent loop runs offline and deterministically.

It shows the exact message protocol (tool calls -> tool results -> final answer) without a GPU.
It is not intelligent: for real behaviour use --llm ollama:qwen2.5:7b (or 3b) in 01_agent_demo.py.
"""
import json
import re

from llmbook.llm import LLM


class ScriptedLLM(LLM):
    name = "scripted (fake, rule-based)"

    def chat(self, messages, tools=None, temperature=0.0, max_tokens=512):
        user = next(m["content"] for m in reversed(messages) if m["role"] == "user")
        done = {m["name"]: json.loads(m["content"]) for m in messages if m["role"] == "tool"}
        order = re.search(r"NM-\d{4}", user, re.I)
        oid = order.group(0).upper() if order else None

        if oid and re.search(r"return|send.*back", user, re.I):
            if "check_return_eligibility" not in done:
                return self._call("check_return_eligibility", order_id=oid)
            r = done["check_return_eligibility"]
            if r.get("eligible"):
                return self._say(f"Yes — order {oid} was delivered {r['days_since_delivery']} days ago, so it is "
                                 "within the 7-day return window. Request a return from My Orders; pickup is free.")
            return self._say(f"Sorry, order {oid} can't be returned: {r['reason']}.")
        if oid and re.search(r"emi|installment|monthly", user, re.I):
            if "get_order" not in done:
                return self._call("get_order", order_id=oid)
            if "calculate" not in done:
                amt = done["get_order"]["amount_taka"]
                return self._call("calculate", expression=f"{amt} * 1.04 / 12")
            return self._say(f"With 12-month EMI (4% bank fee) you would pay about "
                             f"{done['calculate']['result']} Taka per month.")
        if oid and re.search(r"ticket|complain|human", user, re.I):
            if "create_support_ticket" not in done:
                return self._call("create_support_ticket", order_id=oid, issue=user[:120])
            r = done["create_support_ticket"]
            if "error" in r:
                return self._say("I can open a support ticket for this. Shall I go ahead? (yes/no)")
            return self._say(f"Ticket #{r['ticket_id']} is open; a human agent will contact you within 24 hours.")
        if oid:
            if "get_order" not in done:
                return self._call("get_order", order_id=oid)
            o = done["get_order"]
            return self._say(f"Order {oid} ({o.get('product')}) is {o.get('status')}." if "error" not in o else o["error"])
        if "search_handbook" not in done:
            return self._call("search_handbook", query=user)
        top = done["search_handbook"]["results"][0]
        return self._say(f"According to our policy ({top['section']}): {top['text'].split('. ')[0]}.")

    @staticmethod
    def _call(name, **args):
        return {"content": "", "tool_calls": [{"name": name, "arguments": args}]}

    @staticmethod
    def _say(text):
        return {"content": text, "tool_calls": []}
