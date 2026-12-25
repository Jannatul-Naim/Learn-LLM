"""Chapter 5.5-5.6 — Multi-head attention written by hand, then MQA/GQA and their KV-cache savings.

Run:  python ch05_attention/02_multihead_and_gqa.py
"""
import torch
import torch.nn.functional as F

torch.manual_seed(0)
B, T, d_model, n_head = 2, 10, 64, 8
d_head = d_model // n_head
x = torch.randn(B, T, d_model)
W_q, W_k, W_v, W_o = (torch.randn(d_model, d_model) / d_model**0.5 for _ in range(4))


def mha_by_hand(x):
    q, k, v = x @ W_q, x @ W_k, x @ W_v                               # (B, T, d_model)
    # split d_model into n_head chunks: (B, T, H, d_head) -> (B, H, T, d_head)
    split = lambda t: t.view(B, T, n_head, d_head).transpose(1, 2)
    q, k, v = split(q), split(k), split(v)
    scores = q @ k.transpose(-2, -1) / d_head**0.5                    # (B, H, T, T)
    causal = torch.triu(torch.ones(T, T, dtype=torch.bool), 1)
    scores = scores.masked_fill(causal, float("-inf"))
    att = scores.softmax(-1)
    y = att @ v                                                        # (B, H, T, d_head)
    y = y.transpose(1, 2).reshape(B, T, d_model)                       # concatenate heads
    return y @ W_o, att


y1, att = mha_by_hand(x)

# Same thing with the fused (FlashAttention-style) kernel
q = (x @ W_q).view(B, T, n_head, d_head).transpose(1, 2)
k = (x @ W_k).view(B, T, n_head, d_head).transpose(1, 2)
v = (x @ W_v).view(B, T, n_head, d_head).transpose(1, 2)
y2 = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(B, T, d_model) @ W_o
print("hand-written MHA == fused kernel:", torch.allclose(y1, y2, atol=1e-5))
print("attention tensor shape (B, heads, T, T):", tuple(att.shape))
ent = -(att.clamp_min(1e-9).log() * att).sum(-1).mean((0, 2))
print("average attention entropy per head (heads behave differently):", ent.numpy().round(2))

# ---- KV-cache memory: MHA vs GQA vs MQA for real models --------------------------
print("\nKV-cache memory = 2 (K and V) * layers * kv_heads * head_dim * seq_len * bytes")
models = {
    # name: (layers, q_heads, kv_heads, head_dim)
    "Llama-2-7B (MHA)": (32, 32, 32, 128),
    "Qwen2.5-7B (GQA)": (28, 28, 4, 128),
    "Llama-3-8B (GQA)": (32, 32, 8, 128),
    "Qwen2.5-1.5B (GQA)": (28, 12, 2, 128),
}
seq, bytes_per = 8192, 2  # 8k context, fp16
for name, (L, hq, hkv, dh) in models.items():
    gb = 2 * L * hkv * dh * seq * bytes_per / 1024**3
    print(f"  {name:20s} q_heads={hq:2d} kv_heads={hkv:2d}  -> {gb:5.2f} GB per 8k-token sequence")
print("-> GQA shrinks the cache by q_heads/kv_heads, which is why every modern LLM uses it.")
