"""Chapter 6.6 — Count parameters and FLOPs of a Llama/Qwen-style transformer from its config.

Formula per layer (no biases):
  attention:  d*(H*dh) [Q] + 2*d*(Hkv*dh) [K,V] + (H*dh)*d [O]
  MLP (SwiGLU): 3 * d * d_ff
  norms:      2 * d
Plus embeddings V*d (and a separate LM head V*d if weights are not tied).

Run:  python ch06_transformer/param_flops_calculator.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from llmbook.model import GPT, GPTConfig


def count_params(V, d, L, H, Hkv, dh, d_ff, tied, qkv_bias=False):
    attn = d * H * dh + 2 * d * Hkv * dh + H * dh * d
    if qkv_bias:
        attn += H * dh + 2 * Hkv * dh
    mlp = 3 * d * d_ff
    per_layer = attn + mlp + 2 * d
    emb = V * d
    head = 0 if tied else V * d
    return {"per_layer": per_layer, "layers": L * per_layer, "embedding": emb, "lm_head": head,
            "total": L * per_layer + emb + head + d}


def flops_per_token(non_emb_params, L, d, T):
    """Forward ~ 2N (matmuls) + 2*L*T*d (attention scores and weighted sum). Training ~ 3x forward."""
    fwd = 2 * non_emb_params + 2 * L * T * d
    return fwd, 3 * fwd


configs = {
    # name: (vocab, d_model, layers, heads, kv_heads, head_dim, d_ff, tied, qkv_bias)
    "Our Shakespeare GPT": (1024, 384, 6, 6, 2, 64, 1024, True, False),
    "Qwen2.5-0.5B": (151936, 896, 24, 14, 2, 64, 4864, True, True),
    "Qwen2.5-1.5B": (151936, 1536, 28, 12, 2, 128, 8960, True, True),
    "Qwen2.5-3B": (151936, 2048, 36, 16, 2, 128, 11008, True, True),
    "Qwen2.5-7B": (152064, 3584, 28, 28, 4, 128, 18944, False, True),
}

print(f"{'model':22s} {'total':>9s} {'per layer':>10s} {'embedding':>10s} {'emb %':>6s}  "
      f"{'GFLOPs/token fwd':>16s} {'fp16 weights':>12s}")
for name, (V, d, L, H, Hkv, dh, dff, tied, bias) in configs.items():
    p = count_params(V, d, L, H, Hkv, dh, dff, tied, bias)
    fwd, _ = flops_per_token(p["layers"], L, d, 2048)
    print(f"{name:22s} {p['total'] / 1e9:8.3f}B {p['per_layer'] / 1e6:9.2f}M {p['embedding'] / 1e6:9.1f}M "
          f"{(p['embedding'] + p['lm_head']) / p['total']:6.1%}  {fwd / 1e9:16.2f} {p['total'] * 2 / 1024**3:10.2f} GB")

# Verify the formula against our actual PyTorch model
m = GPT(GPTConfig(vocab_size=1024, n_layer=6, n_head=6, n_kv_head=2, n_embd=384))
formula = count_params(1024, 384, 6, 6, 2, 64, 1024, True)["total"]
actual = sum(p.numel() for p in m.parameters())
print(f"\nOur GPT: formula = {formula:,}  PyTorch = {actual:,}  match: {formula == actual}")
print("Official sizes: Qwen2.5-0.5B 0.49B, 1.5B 1.54B, 3B 3.09B, 7B 7.61B parameters.")
