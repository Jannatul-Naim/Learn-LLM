"""Chapter 10.4 — LLM.int8(): emergent outlier features and mixed-precision decomposition.

In large LLMs (> ~6B params) a few hidden dimensions carry activations 20-100x larger
than the rest. Quantizing activations per-token to int8 then destroys the small ones.
LLM.int8() splits the matmul:  X W = X[:, outlier_cols] W[outlier_cols]  (fp16)
                                     + X[:, normal_cols] W[normal_cols]   (int8)

Run:  python ch10_quantizing_llms/03_llm_int8_outliers.py
"""
import torch

torch.manual_seed(0)
T, d_in, d_out = 512, 1024, 1024
X = torch.randn(T, d_in)
outlier_dims = torch.tensor([17, 403, 811])
X[:, outlier_dims] *= 60.0                        # emergent outlier features
W = torch.randn(d_in, d_out) * 0.02
Y_ref = X @ W


def q8_rowwise(A):                                 # per-row (token) absmax int8
    s = A.abs().amax(1, keepdim=True) / 127
    return torch.round(A / s).clamp(-127, 127), s


def q8_colwise(B):                                 # per-output-column absmax int8
    s = B.abs().amax(0, keepdim=True) / 127
    return torch.round(B / s).clamp(-127, 127), s


def int8_matmul(A, B):
    qa, sa = q8_rowwise(A)
    qb, sb = q8_colwise(B)
    return (qa @ qb) * sa * sb                     # int32 accumulate, then rescale ("vector-wise")


def rel_err(Y):
    return ((Y - Y_ref).norm() / Y_ref.norm()).item()


print(f"activation magnitudes: typical |x| ~ {X[:, :10].abs().mean():.2f}, outlier dims ~ {X[:, outlier_dims].abs().mean():.1f}")
print(f"plain int8 (vector-wise) relative error : {rel_err(int8_matmul(X, W)):.4f}")

threshold = 6.0
cols = (X.abs() > threshold).any(0)              # columns that contain any outlier
Y_mixed = X[:, cols] @ W[cols] + int8_matmul(X[:, ~cols], W[~cols])
print(f"LLM.int8 decomposition (threshold {threshold}) : {rel_err(Y_mixed):.4f}   "
      f"({cols.sum().item()} of {d_in} dims kept in fp16 = {cols.float().mean():.2%})")

X_clean = X.clone(); X_clean[:, outlier_dims] /= 60.0
Y_ref = X_clean @ W
print(f"for comparison, int8 with NO outliers     : {rel_err(int8_matmul(X_clean, W)):.4f}")
