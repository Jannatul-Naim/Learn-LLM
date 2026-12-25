"""Chapter 17.3 — A tool-using support agent: watch the loop step by step.

    python ch17_agents/01_agent_demo.py                              # offline, fake rule-based 'LLM'
    python ch17_agents/01_agent_demo.py --llm ollama:qwen2.5:7b      # real tool calling (ollama pull qwen2.5:7b)
    python ch17_agents/01_agent_demo.py --llm ollama:qwen2.5:7b --interactive
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from novamart_tools import ALL_TOOLS, SYSTEM, init_db, set_embedder
from scripted_llm import ScriptedLLM

from llmbook.agent import Agent
from llmbook.llm import make_llm

ap = argparse.ArgumentParser()
ap.add_argument("--llm", default="scripted")
ap.add_argument("--embedder", default="hashing")
ap.add_argument("--interactive", action="store_true")
ap.add_argument("--auto_confirm", action="store_true", help="allow side-effect tools without asking (don't!)")
args = ap.parse_args()

init_db()
if args.embedder != "hashing":
    set_embedder(args.embedder)
llm = ScriptedLLM() if args.llm == "scripted" else make_llm(args.llm)


def ask_human(name, arguments):
    if args.auto_confirm:
        return True
    if not args.interactive:
        print(f"  ? confirmation needed for {name}({arguments}) -> auto-DENIED in non-interactive demo")
        return False
    return input(f"  Allow {name}({json.dumps(arguments)})? [y/N] ").strip().lower() == "y"


agent = Agent(llm, ALL_TOOLS, SYSTEM, max_steps=6, confirm=ask_human)
print(f"LLM: {llm.name}\nTools:")
for t in ALL_TOOLS:
    print(f"  - {t.name}{' (side effect)' if t.side_effect else ''}: {t.description.splitlines()[0]}")
print("\nJSON schema the model sees for get_order:\n" + json.dumps(ALL_TOOLS[1].schema(), indent=2))

questions = ["Where is my order NM-1003?",
             "Can I return order NM-1001?",
             "I want to return my headphones, order NM-1004",
             "How much per month is order NM-1005 on 12 month EMI?",
             "Do you deliver on Fridays?",
             "Please open a complaint ticket for order NM-1002, the charger stopped working"]
if args.interactive:
    questions = iter(lambda: input("\nYou: ").strip(), "")
for q in questions:
    print(f"\nUser: {q}")
    res = agent.run(q)
    print(f"Agent ({len(res.steps)} tool calls, {res.seconds:.2f}s): {res.answer}")
