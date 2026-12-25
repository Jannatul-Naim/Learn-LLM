"""Chapter 10.5 — GPTQ from scratch: error-compensating quantization with second-order info.

Round-to-nearest (RTN) quantizes each weight independently. GPTQ quantizes the columns of W
one at a time and, after each one, updates the NOT-yet-quantized columns to cancel the error
it just made, using the inverse Hessian H^{-1} of the layer's least-squares objective

    min_Ŵ || W X - Ŵ X ||²      with  H = 2 X Xᵀ   (X = calibration inputs to this layer)

Update after quantizing column q (Optimal Brain Surgeon formula):
    err   = (w_q - quant(w_q)) / [H^{-1}]_qq
    W[:, q+1:] -= err ⊗ [H^{-1}]_{q, q+1:}

Run (after Chapter 7):  python ch10_quantizing_llms/04_gptq_from_scratch.py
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
from llmbook.utils import CKPT, get_device, load_shakespeare, seed_everything

BITS, GROUP = 3, 64            # try 4 as well — GPTQ's advantage grows as bits shrink


def quant_rtn_cols(w, scale):
    qmax = 2 ** (BITS - 1) - 1
    return torch.clamp(torch.round(w / scale), -qmax, qmax) * scale


@torch.no_grad()
def gptq_quantize(W, H, damp=0.01):
    """W: (out, in) weight; H: (in, in) = 2 X X^T accumulated over calibration tokens."""
    W = W.clone().float()
    n = W.shape[1]
    dead = torch.diag(H) == 0
    H[dead, dead] = 1
    W[:, dead] = 0
    H += damp * torch.mean(torch.diag(H)) * torch.eye(n, device=W.device)   # dampening for stability
    Hinv = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(H)), upper=True)
    Q = torch.zeros_like(W)
    qmax = 2 ** (BITS - 1) - 1
    for i in range(n):
        if i % GROUP == 0:      # group-wise scale from the (already error-updated) weights
            scale = W[:, i:i + GROUP].abs().amax(1, keepdim=True).clamp(min=1e-8) / qmax
        w = W[:, i]
        q = quant_rtn_cols(w.unsqueeze(1), scale).squeeze(1)
        Q[:, i] = q
        err = (w - q) / Hinv[i, i]
        W[:, i + 1:] -= err.unsqueeze(1) @ Hinv[i, i + 1:].unsqueeze(0)   # compensate!
    return Q


@torch.no_grad()
def rtn_quantize(W):
    out, n = W.shape
    g = W.float().reshape(out, n // GROUP, GROUP)
    scale = g.abs().amax(-1, keepdim=True).clamp(min=1e-8) / (2 ** (BITS - 1) - 1)
    return quant_rtn_cols(g, scale).reshape(out, n)


def main():
    device = get_device()
    seed_everything(0)
    model, ckpt = load_checkpoint(CKPT / "gpt_shakespeare.pt", device)
    tok = ByteBPE.load(ckpt["tokenizer"])
    ids = np.array(tok.encode(load_shakespeare()), dtype=np.int64)
    n = int(0.9 * len(ids))
    train, val = torch.from_numpy(ids[:n]), torch.from_numpy(ids[n:])
    T = model.cfg.block_size

    def batch(data, k, seed):
        g = torch.Generator().manual_seed(seed)
        s = torch.randint(0, len(data) - T - 1, (k,), generator=g)
        return (torch.stack([data[i:i + T] for i in s]).to(device),
                torch.stack([data[i + 1:i + T + 1] for i in s]).to(device))

    @torch.no_grad()
    def ppl(m):
        m.eval()
        x, y = batch(val, 64, 123)
        return math.exp(sum(m(x[i:i + 16], y[i:i + 16])[1].item() for i in range(0, 64, 16)) / 4)

    calib_x, _ = batch(train, 32, 7)          # 32 sequences of calibration data
    ref = ppl(model)
    print(f"fp32 val perplexity: {ref:.3f}")

    # --- RTN -------------------------------------------------------------
    rtn = copy.deepcopy(model)
    for name, mod in rtn.named_modules():
        if isinstance(mod, torch.nn.Linear) and "lm_head" not in name:
            mod.weight.data = rtn_quantize(mod.weight.data).to(mod.weight.dtype)
    p_rtn = ppl(rtn)
    print(f"RTN  {BITS}-bit g{GROUP} perplexity: {p_rtn:.3f}")

    # --- GPTQ: quantize block by block, feeding the QUANTIZED model's activations forward ----
    gq = copy.deepcopy(model).eval()
    linears = [(n, m) for n, m in gq.named_modules() if isinstance(m, torch.nn.Linear) and "lm_head" not in n]
    for li, (name, mod) in enumerate(linears):
        H = torch.zeros(mod.in_features, mod.in_features, device=device)
        count = [0]

        def hook(m, inp, out):
            x = inp[0].reshape(-1, inp[0].shape[-1]).float()
            H.mul_(count[0] / (count[0] + x.shape[0]))
            count[0] += x.shape[0]
            x = math.sqrt(2 / count[0]) * x
            H.add_(x.T @ x)
        h = mod.register_forward_hook(hook)
        with torch.no_grad():
            for i in range(0, len(calib_x), 8):
                gq(calib_x[i:i + 8])                # earlier layers are already quantized
        h.remove()
        mod.weight.data = gptq_quantize(mod.weight.data, H).to(mod.weight.dtype)
    p_gq = ppl(gq)
    print(f"GPTQ {BITS}-bit g{GROUP} perplexity: {p_gq:.3f}")
    gap = p_rtn - ref
    if gap > 0.1:
        print(f"GPTQ recovered {(p_rtn - p_gq) / gap:.0%} of the perplexity lost by round-to-nearest.")
    else:
        print("RTN is already almost lossless at this bit-width; GPTQ has nothing to recover. Try BITS = 3 or 2.")


if __name__ == "__main__":
    main()
