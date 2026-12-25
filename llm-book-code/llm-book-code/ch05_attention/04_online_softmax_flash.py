"""Chapter 5.8 — The idea behind FlashAttention: online (streaming) softmax.

Standard attention materializes the full T x T score matrix. FlashAttention processes K/V
in blocks and keeps only a running max m, running denominator l and running output o:

    m_new = max(m, max(s_block))
    l_new = l * exp(m - m_new) + sum(exp(s_block - m_new))
    o_new = o * exp(m - m_new) + exp(s_block - m_new) @ V_block
    final = o / l

Exact same result, O(T) memory instead of O(T^2).

Run:  python ch05_attention/04_online_softmax_flash.py
"""
import numpy as np

rng = np.random.default_rng(0)
T, d, block = 1024, 64, 128
Q, K, V = rng.normal(size=(T, d)), rng.normal(size=(T, d)), rng.normal(size=(T, d))
scale = 1 / np.sqrt(d)


def standard_attention(Q, K, V):
    S = Q @ K.T * scale                       # T x T matrix in memory
    P = np.exp(S - S.max(1, keepdims=True))
    return (P / P.sum(1, keepdims=True)) @ V


def flash_attention(Q, K, V, block):
    out = np.zeros_like(Q)
    for i in range(0, T, block):              # each query block (parallel on a GPU)
        q = Q[i:i + block]
        m = np.full((len(q), 1), -np.inf)     # running max
        l = np.zeros((len(q), 1))             # running softmax denominator
        o = np.zeros((len(q), d))             # running (unnormalized) output
        for j in range(0, T, block):          # stream over key/value blocks
            s = q @ K[j:j + block].T * scale  # only a block x block tile
            m_new = np.maximum(m, s.max(1, keepdims=True))
            p = np.exp(s - m_new)
            correction = np.exp(m - m_new)
            l = l * correction + p.sum(1, keepdims=True)
            o = o * correction + p @ V[j:j + block]
            m = m_new
        out[i:i + block] = o / l
    return out


a, b = standard_attention(Q, K, V), flash_attention(Q, K, V, block)
print("max |standard - flash| =", np.abs(a - b).max())
print(f"peak score memory: standard {T * T * 8 / 1024**2:.1f} MB vs tiled {block * block * 8 / 1024:.1f} KB")
