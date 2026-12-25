"""Chapter 17.5 — Structured output: turn a messy customer message into validated JSON.

A pydantic model defines the schema; the LLM must return JSON matching it; on a validation
error the error message is fed back and the model retries (structured_call in llmbook/agent.py).

    python ch17_agents/02_structured_output.py --llm ollama:qwen2.5:3b
    (Ollama/vLLM also support grammar-constrained JSON: Ollama `format=<json schema>`,
     vLLM `guided_json` — the model then CAN'T produce invalid JSON.)
"""
import argparse
import sys
from enum import Enum
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pydantic import BaseModel, Field

from llmbook.agent import structured_call
from llmbook.llm import LLM, make_llm


class Category(str, Enum):
    delivery = "delivery"
    payment = "payment"
    return_refund = "return_refund"
    warranty = "warranty"
    account = "account"
    other = "other"


class Ticket(BaseModel):
    category: Category
    order_id: str | None = Field(None, pattern=r"^NM-\d{4}$", description="like NM-1001, or null")
    urgency: int = Field(..., ge=1, le=5, description="1 = low, 5 = very urgent")
    sentiment: str = Field(..., pattern="^(positive|neutral|negative)$")
    summary: str = Field(..., max_length=120)


class FlakyFakeLLM(LLM):
    """Offline stand-in that first returns INVALID JSON, then a valid object — to show the retry loop."""
    name = "fake (invalid first, then valid)"

    def __init__(self):
        self.n = 0

    def chat(self, messages, tools=None, temperature=0.0, max_tokens=512):
        self.n += 1
        first_try = messages[-1]["role"] == "user" and "invalid" not in messages[-1]["content"]
        if first_try:                                  # a typical first mistake: wrong enum, bad id, missing fields
            return {"content": 'Sure! ```json\n{"category": "refund", "order_id": "1006", "urgency": 9}\n```', "tool_calls": []}
        if "panjabi" in messages[1]["content"]:
            return {"content": '{"category": "return_refund", "order_id": "NM-1006", "urgency": 4, '
                               '"sentiment": "negative", "summary": "Panjabi too small; wants refund to bKash"}', "tool_calls": []}
        return {"content": '{"category": "account", "order_id": null, "urgency": 1, "sentiment": "positive", '
                           '"summary": "Happy with phone; asks how to download invoice"}', "tool_calls": []}


ap = argparse.ArgumentParser()
ap.add_argument("--llm", default="fake")
args = ap.parse_args()
llm = FlakyFakeLLM() if args.llm == "fake" else make_llm(args.llm)

messages = [
    "assalamu alaikum, the panjabi from order NM-1006 is too small!! i want my money back to bkash asap",
    "Love the new phone, delivery was super fast. Just wondering how to download the invoice?",
]
for m in messages:
    print(f"\nInput: {m}")
    ticket, retries = structured_call(llm, f"Extract a support ticket from this customer message:\n{m}", Ticket)
    print(f"Valid after {retries} retr{'y' if retries == 1 else 'ies'} -> {ticket.model_dump_json()}")
    if args.llm == "fake":
        print("  (first reply was rejected: category 'refund' not in enum, order_id '1006' fails the NM-#### pattern,"
              " urgency 9 > 5, sentiment and summary missing)")
