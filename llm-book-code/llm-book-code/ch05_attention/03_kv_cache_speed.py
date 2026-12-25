"""Chapter 5.7 — KV cache: generation speed with and without caching.

Without a cache, step t recomputes attention over all t tokens: O(T^2) total work for
T tokens. With a cache, each step processes only the new token: O(T) projections.

Run:  python ch05_attention/03_kv_cache_speed.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from llmbook.model import GPT, GPTConfig
from llmbook.utils import Timer, get_device

device = get_device()
torch.manual_seed(0)
cfg = GPTConfig(vocab_size=1024, block_size=512, n_layer=6, n_head=6, n_kv_head=2, n_embd=384)
model = GPT(cfg).to(device).eval()
prompt = torch.randint(0, cfg.vocab_size, (1, 16), device=device)

for new_tokens in [64, 256, 480]:
    with Timer() as t_nc:
        a = model.generate(prompt, new_tokens, temperature=0, use_cache=False)
    with Timer() as t_c:
        b = model.generate(prompt, new_tokens, temperature=0, use_cache=True)
    print(f"{new_tokens:4d} new tokens on {device}: no cache {t_nc.elapsed:6.2f}s | "
          f"KV cache {t_c.elapsed:6.2f}s | speed-up {t_nc.elapsed / t_c.elapsed:4.1f}x | "
          f"identical output: {torch.equal(a, b)}")
