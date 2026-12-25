"""Chapter 10.3 — Quantize OUR trained GPT with every scheme and measure the damage.

For each scheme we quantize->dequantize all Linear weights (embeddings and LM head stay
in full precision, as real tools do) and measure validation perplexity and model size.

Run (after Chapter 7 training):  python ch10_quantizing_llms/02_quantize_our_gpt.py
"""
import copy
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from llmbook.bpe import ByteBPE
from llmbook.model import load_checkpoint
from llmbook.quant import BITS, fake_quantize_model, sqnr_db
from llmbook.utils import CKPT, get_device, load_shakespeare, seed_everything

device = get_device()
seed_everything(0)
base, ckpt = load_checkpoint(CKPT / "gpt_shakespeare.pt", device)
tok = ByteBPE.load(ckpt["tokenizer"])
ids = np.array(tok.encode(load_shakespeare()), dtype=np.int64)
val = torch.from_numpy(ids[int(0.9 * len(ids)):])
T = base.cfg.block_size


@torch.no_grad()
def perplexity(model, n_windows=64):
    model.eval()
    starts = torch.linspace(0, len(val) - T - 2, n_windows).long()   # same windows for every scheme
    x = torch.stack([val[s:s + T] for s in starts]).to(device)
    y = torch.stack([val[s + 1:s + 1 + T] for s in starts]).to(device)
    losses = []
    for i in range(0, n_windows, 16):
        _, loss = model(x[i:i + 16], y[i:i + 16])
        losses.append(loss.item())
    return math.exp(sum(losses) / len(losses))


linear_params = sum(m.weight.numel() for n, m in base.named_modules()
                    if isinstance(m, torch.nn.Linear) and "lm_head" not in n)
other_params = sum(p.numel() for p in base.parameters()) - linear_params
print(f"Linear-layer params: {linear_params:,}  (embeddings/norms kept in fp32: {other_params:,})\n")

ref_ppl = perplexity(base)
w_ref = base.blocks[0].mlp.down_proj.weight.detach().float().clone()
print(f"{'scheme':14s} {'bits/w':>7s} {'linear MB':>10s} {'val ppl':>9s} {'Δppl':>8s} {'SQNR(layer0)':>13s}")
print(f"{'fp32':14s} {32:7.2f} {linear_params * 4 / 1024**2:10.2f} {ref_ppl:9.3f} {0:+8.3f} {'—':>13s}")
for scheme in ["int8_tensor", "int8_channel", "int4_channel", "int4_group", "nf4", "nf4_dq", "int3_group"]:
    m = fake_quantize_model(copy.deepcopy(base), scheme, group_size=64)
    ppl = perplexity(m)
    s = sqnr_db(w_ref, m.blocks[0].mlp.down_proj.weight.detach().float())
    print(f"{scheme:14s} {BITS[scheme]:7.2f} {linear_params * BITS[scheme] / 8 / 1024**2:10.2f} "
          f"{ppl:9.3f} {ppl - ref_ppl:+8.3f} {s:11.2f}dB")

print("\nTypical result: 8-bit is ~free, 4-bit group/NF4 costs a little, 3-bit starts to hurt.")
print("Larger models tolerate quantization better than this tiny one (more redundancy).")
