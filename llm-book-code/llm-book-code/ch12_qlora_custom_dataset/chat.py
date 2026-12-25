"""Chat with your fine-tuned model in the terminal.

    python ch12_qlora_custom_dataset/chat.py --config ch12_qlora_custom_dataset/configs/qwen2.5-3b_8gb.yaml
    python ch12_qlora_custom_dataset/chat.py --config ch12_qlora_custom_dataset/configs/qwen2.5-3b_8gb.yaml --question "Do you deliver to Sylhet?"
    python ch12_qlora_custom_dataset/chat.py --config ch12_qlora_custom_dataset/configs/qwen2.5-3b_8gb.yaml --merged outputs/merged-model
"""
from __future__ import annotations

import argparse

from hf_utils import (build_messages, generate, load_config, load_finetuned, load_model,
                   load_tokenizer, resolve)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--adapter", help="LoRA adapter dir (default: training.output_dir)")
    ap.add_argument("--merged", help="use a merged model folder instead of base+adapter")
    ap.add_argument("--question", help="ask one question and exit")
    ap.add_argument("--temperature", type=float, default=0.3)
    ap.add_argument("--max_new_tokens", type=int, default=256)
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.merged:
        path = str(resolve(args.merged))
        tok, model = load_tokenizer(path), load_model(path)
    else:
        model, tok = load_finetuned(cfg, args.adapter)
    system = cfg["data"].get("system_prompt", "").strip()

    def ask(q: str) -> str:
        return generate(model, tok, build_messages(system, q), args.max_new_tokens, args.temperature)

    if args.question:
        print(ask(args.question))
        return

    print("Fine-tuned model ready. Type your question (or 'quit').\n")
    while True:
        try:
            q = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if q.lower() in {"quit", "exit", "q"}:
            break
        if q:
            print(f"Bot: {ask(q)}\n")


if __name__ == "__main__":
    main()
