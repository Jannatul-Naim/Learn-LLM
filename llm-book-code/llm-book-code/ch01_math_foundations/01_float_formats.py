"""Chapter 1.6 — How computers store real numbers: FP32, FP16, BF16 (and why it matters for LLMs).

Run:  python ch01_math_foundations/01_float_formats.py
"""
import struct

import torch

FORMATS = {
    #           sign, exponent, mantissa bits
    "float32": (1, 8, 23),
    "float16": (1, 5, 10),
    "bfloat16": (1, 8, 7),
}


def bits_of(x: float, dtype) -> str:
    """Return the raw bit pattern of x stored as dtype, split into sign|exponent|mantissa."""
    t = torch.tensor([x], dtype=dtype)
    if dtype == torch.float32:
        raw = struct.unpack(">I", struct.pack(">f", t.item()))[0]
        s, e, m = FORMATS["float32"]
        b = f"{raw:032b}"
    else:
        raw = t.view(torch.int16).item() & 0xFFFF
        s, e, m = FORMATS["float16" if dtype == torch.float16 else "bfloat16"]
        b = f"{raw:016b}"
    return f"{b[:s]} | {b[s:s + e]} | {b[s + e:]}"


print("Bit layouts of 0.1 (sign | exponent | mantissa)")
for name, dt in [("float32", torch.float32), ("float16", torch.float16), ("bfloat16", torch.bfloat16)]:
    stored = torch.tensor(0.1, dtype=dt).item()
    print(f"  {name:9s} {bits_of(0.1, dt):40s} stored value = {stored:.10f}")

print("\nRange and precision of each format (torch.finfo)")
print(f"  {'dtype':9s} {'bits':>4s} {'max':>12s} {'smallest normal':>16s} {'machine eps':>12s}")
for name, dt in [("float32", torch.float32), ("float16", torch.float16), ("bfloat16", torch.bfloat16)]:
    fi = torch.finfo(dt)
    print(f"  {name:9s} {fi.bits:4d} {fi.max:12.4g} {fi.tiny:16.4g} {fi.eps:12.4g}")

print("\nWhy FP16 training needs loss scaling: overflow and underflow")
big, small = 70000.0, 1e-8
for name, dt in [("float16", torch.float16), ("bfloat16", torch.bfloat16)]:
    print(f"  {name:9s} 70000 -> {torch.tensor(big, dtype=dt).item():<10}  1e-8 -> {torch.tensor(small, dtype=dt).item()}")

print("\nPrecision loss: adding a small update to a large weight")
for name, dt in [("float32", torch.float32), ("float16", torch.float16), ("bfloat16", torch.bfloat16)]:
    w = torch.tensor(1.0, dtype=dt)
    upd = torch.tensor(1e-3, dtype=dt)
    print(f"  {name:9s} 1.0 + 0.001 = {(w + upd).item():.6f}")
print("  -> bfloat16 can't represent 1.001! This is why optimizers keep FP32 'master weights'.")

print("\nMemory for 1 billion parameters:")
for name, b in [("float32", 4), ("float16/bfloat16", 2), ("int8", 1), ("4-bit", 0.5)]:
    print(f"  {name:17s} {b * 1e9 / 1024**3:6.2f} GB")
