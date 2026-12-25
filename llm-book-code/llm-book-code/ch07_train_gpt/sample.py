"""Chapter 7.5 — Decoding strategies: greedy, temperature, top-k, top-p (nucleus).

Run:  python ch07_train_gpt/sample.py --prompt "JULIET:" --tokens 150
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from llmbook.bpe import ByteBPE
from llmbook.model import load_checkpoint
from llmbook.utils import CKPT, get_device

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", default=str(CKPT / "gpt_shakespeare.pt"))
ap.add_argument("--prompt", default="JULIET:\n")
ap.add_argument("--tokens", type=int, default=120)
args = ap.parse_args()

device = get_device()
model, ckpt = load_checkpoint(args.ckpt, device)
tok = ByteBPE.load(ckpt["tokenizer"])
prompt = torch.tensor([tok.encode(args.prompt)], device=device)

settings = [
    ("greedy (temperature 0)", dict(temperature=0)),
    ("temperature 0.7", dict(temperature=0.7)),
    ("temperature 1.5 (too random)", dict(temperature=1.5)),
    ("top-k 20, T=0.9", dict(temperature=0.9, top_k=20)),
    ("top-p 0.9, T=0.9", dict(temperature=0.9, top_p=0.9)),
]
for name, kw in settings:
    torch.manual_seed(0)
    out = model.generate(prompt, args.tokens, **kw)
    print(f"\n===== {name} =====\n{tok.decode(out[0].tolist())}")
