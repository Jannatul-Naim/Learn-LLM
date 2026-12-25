"""LoRA and QLoRA from scratch (Chapters 11).

  LoRALinear:  y = W x + (alpha/r) * B(A(dropout(x)))      W frozen, A,B trainable
  NF4Linear:   a frozen Linear whose weight is STORED as 4-bit NF4 codes + absmax,
               dequantized on the fly in forward()  -> our own mini bitsandbytes
  QLoRA = LoRALinear wrapped around an NF4Linear.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .quant import NF4_BNB


class NF4Linear(nn.Module):
    """Frozen 4-bit linear layer. Two 4-bit codes are packed into each uint8 byte."""

    def __init__(self, linear: nn.Linear, block_size: int = 64, compute_dtype=torch.float32):
        super().__init__()
        w = linear.weight.data.float()
        self.in_features, self.out_features = linear.in_features, linear.out_features
        self.block_size, self.compute_dtype = block_size, compute_dtype
        flat = w.reshape(-1, block_size)
        absmax = flat.abs().amax(1, keepdim=True).clamp(min=1e-12)
        codes = ((flat / absmax).unsqueeze(-1) - NF4_BNB.to(w.device)).abs().argmin(-1).to(torch.uint8)
        codes = codes.reshape(-1)
        packed = (codes[0::2] << 4) | codes[1::2]                 # 2 codes per byte
        self.register_buffer("packed", packed)
        self.register_buffer("absmax", absmax.squeeze(1).to(torch.float16))
        self.register_buffer("codebook", NF4_BNB.clone())
        self.bias = None if linear.bias is None else nn.Parameter(linear.bias.data.clone(), requires_grad=False)

    def dequantize(self):
        hi, lo = self.packed >> 4, self.packed & 0x0F
        codes = torch.stack([hi, lo], dim=1).reshape(-1).long()
        w = self.codebook[codes].reshape(-1, self.block_size) * self.absmax.float().unsqueeze(1)
        return w.reshape(self.out_features, self.in_features).to(self.compute_dtype)

    def forward(self, x):
        return F.linear(x, self.dequantize().to(x.dtype), self.bias)

    def storage_bytes(self):
        return self.packed.numel() + self.absmax.numel() * 2


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Module, r: int = 8, alpha: float = 16, dropout: float = 0.05):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False                                # freeze the pretrained weight
        in_f, out_f = base.in_features, base.out_features
        self.r, self.scaling = r, alpha / r
        self.lora_A = nn.Parameter(torch.empty(r, in_f))
        self.lora_B = nn.Parameter(torch.zeros(out_f, r))         # B = 0  ->  ΔW = 0 at start
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))     # same init as PEFT
        self.dropout = nn.Dropout(dropout)
        self.merged = False

    @property
    def in_features(self):
        return self.base.in_features

    @property
    def out_features(self):
        return self.base.out_features

    def forward(self, x):
        y = self.base(x)
        if not self.merged:
            y = y + (self.dropout(x) @ self.lora_A.t() @ self.lora_B.t()) * self.scaling
        return y

    @torch.no_grad()
    def merge(self):
        """W <- W + (alpha/r) B A. Only possible for a full-precision base layer."""
        assert isinstance(self.base, nn.Linear), "dequantize the base before merging"
        self.base.weight += (self.lora_B @ self.lora_A) * self.scaling
        self.merged = True


def inject_lora(model: nn.Module, targets=("q_proj", "k_proj", "v_proj", "o_proj",
                                           "gate_proj", "up_proj", "down_proj"),
                r=8, alpha=16, dropout=0.05, quantize_base=False):
    """Replace target Linear layers with LoRA-wrapped ones (optionally with an NF4 base = QLoRA)."""
    for p in model.parameters():
        p.requires_grad = False
    for name, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            if child_name in targets and isinstance(child, nn.Linear):
                base = NF4Linear(child).to(child.weight.device) if quantize_base else child
                setattr(module, child_name, LoRALinear(base, r, alpha, dropout).to(child.weight.device))
    return model


def lora_state_dict(model):
    return {k: v for k, v in model.state_dict().items() if "lora_" in k}


def count_trainable(model):
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total


def merge_and_unload(model: nn.Module) -> nn.Module:
    """Merge every LoRALinear into its base Linear and put the plain Linear back (like PEFT's)."""
    for module in list(model.modules()):
        for child_name, child in list(module.named_children()):
            if isinstance(child, LoRALinear):
                child.merge()
                setattr(module, child_name, child.base)
    return model
