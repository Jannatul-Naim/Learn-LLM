"""Web demo for your fine-tuned model (Gradio).

    python ch12_qlora_custom_dataset/app.py --config ch12_qlora_custom_dataset/configs/qwen2.5-3b_8gb.yaml          # base (4-bit) + adapter
    python ch12_qlora_custom_dataset/app.py --config ch12_qlora_custom_dataset/configs/qwen2.5-3b_8gb.yaml --share  # public link (handy on Colab)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import gradio as gr  # noqa: E402

from hf_utils import generate, load_config, load_finetuned  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--adapter")
    ap.add_argument("--share", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    model, tok = load_finetuned(cfg, args.adapter)
    system = cfg["data"].get("system_prompt", "").strip()

    def respond(message, history, temperature, compare):
        msgs = [{"role": "system", "content": system}] if system else []
        for turn in history:
            msgs.append({"role": turn["role"], "content": turn["content"]})
        msgs.append({"role": "user", "content": message})
        answer = generate(model, tok, msgs, 256, temperature)
        if compare:
            with model.disable_adapter():
                base = generate(model, tok, msgs, 256, temperature)
            answer = f"**Fine-tuned:** {answer}\n\n---\n**Base model (no fine-tuning):** {base}"
        return answer

    demo = gr.ChatInterface(
        respond,
        title=cfg.get("project_name", "Fine-tuned LLM"),
        description=f"QLoRA fine-tuned {cfg['model']['base_model']}",
        additional_inputs=[
            gr.Slider(0.0, 1.0, value=0.3, step=0.05, label="Temperature"),
            gr.Checkbox(value=False, label="Compare with base model"),
        ],
        examples=[["How long does delivery take outside Dhaka?", 0.3, True],
                  ["Can I pay with bKash?", 0.3, True],
                  ["My phone stopped charging after 2 weeks. What do I do?", 0.3, True]],
    )
    demo.launch(share=args.share)


if __name__ == "__main__":
    main()
