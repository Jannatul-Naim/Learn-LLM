"""Quantization from scratch (Part II of the book).

All functions are "fake-quant": they return the DEQUANTIZED tensor (same dtype as input)
plus the integer codes/scales, so you can measure exactly how much information each
scheme destroys. Real kernels (bitsandbytes, llama.cpp) store the codes and do the
dequantization inside the matmul.
"""
from __future__ import annotations

import math

import torch

# ---------------------------------------------------------------------------
# Chapter 9: uniform (integer) quantization
# ---------------------------------------------------------------------------


def quantize_symmetric(w: torch.Tensor, bits: int = 8, dim=None):
    """absmax: scale = max|w| / (2^(b-1)-1);  q = round(w/scale) in [-qmax, qmax]."""
    qmax = 2 ** (bits - 1) - 1
    amax = w.abs().amax() if dim is None else w.abs().amax(dim=dim, keepdim=True)
    scale = amax.clamp(min=1e-12) / qmax
    q = torch.clamp(torch.round(w / scale), -qmax, qmax)
    return q * scale, q.to(torch.int8 if bits <= 8 else torch.int16), scale


def quantize_asymmetric(w: torch.Tensor, bits: int = 8, dim=None):
    """zero-point: map [min, max] onto [0, 2^b - 1].  w ≈ scale * (q - z)."""
    qmax = 2 ** bits - 1
    lo = w.amin() if dim is None else w.amin(dim=dim, keepdim=True)
    hi = w.amax() if dim is None else w.amax(dim=dim, keepdim=True)
    scale = (hi - lo).clamp(min=1e-12) / qmax
    z = torch.round(-lo / scale)
    q = torch.clamp(torch.round(w / scale) + z, 0, qmax)
    return (q - z) * scale, q.to(torch.uint8), (scale, z)


def quantize_groupwise(w: torch.Tensor, bits: int = 4, group_size: int = 64, symmetric: bool = True):
    """Split each row into groups of `group_size` along the input dimension, one scale per group."""
    out_f, in_f = w.shape
    assert in_f % group_size == 0, "in_features must be divisible by group_size"
    g = w.reshape(out_f, in_f // group_size, group_size)
    fn = quantize_symmetric if symmetric else quantize_asymmetric
    deq, q, scale = fn(g, bits, dim=-1)
    return deq.reshape(out_f, in_f), q, scale


# ---------------------------------------------------------------------------
# Chapter 10: NormalFloat-4 (NF4) as in QLoRA
# ---------------------------------------------------------------------------

def build_nf4_codebook(offset: float = 0.9677083) -> torch.Tensor:
    """Construct the 16 NF4 values from quantiles of N(0,1), normalized to [-1, 1].

    QLoRA uses an asymmetric construction so that 0 is exactly representable:
    8 positive levels from quantiles of the upper half, 7 negative from the lower half, plus 0.
    """
    from statistics import NormalDist
    nd = NormalDist()
    pos = [nd.inv_cdf(p) for p in torch.linspace(offset, 0.5, 9)[:-1].tolist()]   # 8 positive
    neg = [-nd.inv_cdf(p) for p in torch.linspace(offset, 0.5, 8)[:-1].tolist()]  # 7 negative
    vals = sorted(pos + [0.0] + neg)
    t = torch.tensor(vals)
    return t / t.abs().max()


# The exact table hard-coded in bitsandbytes (for comparison)
NF4_BNB = torch.tensor([
    -1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453,
    -0.28444138169288635, -0.18477343022823334, -0.09105003625154495, 0.0,
    0.07958029955625534, 0.16093020141124725, 0.24611230194568634, 0.33791524171829224,
    0.44070982933044434, 0.5626170039176941, 0.7229568362236023, 1.0])


def quantize_codebook(w: torch.Tensor, codebook: torch.Tensor, block_size: int = 64):
    """Blockwise absmax normalization, then round each value to the NEAREST codebook entry."""
    flat = w.reshape(-1, block_size)
    absmax = flat.abs().amax(dim=1, keepdim=True).clamp(min=1e-12)
    normed = flat / absmax                                            # now in [-1, 1]
    idx = (normed.unsqueeze(-1) - codebook.to(w.device)).abs().argmin(-1)   # 4-bit codes
    deq = codebook.to(w.device)[idx] * absmax
    return deq.reshape(w.shape), idx.to(torch.uint8), absmax.squeeze(1)


def double_quantize_absmax(absmax: torch.Tensor, block_size: int = 256):
    """QLoRA 'double quantization': quantize the fp32 absmax constants themselves to 8-bit
    (blocks of 256), after subtracting their mean. Returns dequantized absmax."""
    n = absmax.numel()
    pad = (-n) % block_size
    a = torch.cat([absmax, absmax.new_zeros(pad)]) if pad else absmax
    mean = a[:n].mean()
    deq, _, _ = quantize_symmetric((a - mean).reshape(-1, block_size), bits=8, dim=1)
    return (deq.reshape(-1)[:n] + mean)


def nf4_bits_per_param(block_size=64, double_quant=True, dq_block=256):
    if double_quant:
        return 4 + 8 / block_size + 32 / (block_size * dq_block)
    return 4 + 32 / block_size


# ---------------------------------------------------------------------------
# Applying a scheme to every Linear layer of a model
# ---------------------------------------------------------------------------

@torch.no_grad()
def fake_quantize_model(model, scheme: str, group_size: int = 64, skip=("lm_head", "tok_emb")):
    """Replace each nn.Linear weight with its quantize->dequantize version (in place).

    scheme: 'int8_tensor', 'int8_channel', 'int4_channel', 'int4_group', 'nf4', 'nf4_dq', 'int3_group'
    """
    cb = NF4_BNB
    for name, mod in model.named_modules():
        if not isinstance(mod, torch.nn.Linear) or any(s in name for s in skip):
            continue
        w = mod.weight.data.float()
        if scheme == "int8_tensor":
            deq, _, _ = quantize_symmetric(w, 8)
        elif scheme == "int8_channel":
            deq, _, _ = quantize_symmetric(w, 8, dim=1)
        elif scheme == "int4_channel":
            deq, _, _ = quantize_symmetric(w, 4, dim=1)
        elif scheme == "int4_group":
            deq, _, _ = quantize_groupwise(w, 4, group_size)
        elif scheme == "int3_group":
            deq, _, _ = quantize_groupwise(w, 3, group_size)
        elif scheme in ("nf4", "nf4_dq"):
            deq, idx, absmax = quantize_codebook(w, cb, group_size)
            if scheme == "nf4_dq":
                absmax = double_quantize_absmax(absmax)
                deq = (cb[idx.long()] * absmax.unsqueeze(1)).reshape(w.shape)
        else:
            raise ValueError(scheme)
        mod.weight.data.copy_(deq.to(mod.weight.dtype))
    return model


BITS = {"fp32": 32, "bf16": 16, "int8_tensor": 8, "int8_channel": 8 + 32 / 384, "int4_channel": 4.1,
        "int4_group": 4 + 16 / 64, "int3_group": 3 + 16 / 64, "nf4": 4 + 32 / 64,
        "nf4_dq": nf4_bits_per_param()}


def sqnr_db(w, deq):
    """Signal-to-quantization-noise ratio in dB (higher = better). Each extra bit adds ~6 dB."""
    return 10 * math.log10((w.pow(2).sum() / (w - deq).pow(2).sum().clamp(min=1e-30)).item())
