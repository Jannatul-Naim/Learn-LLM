"""Appendix A — Check that your PC is ready for every chapter.

Run:  python setup/check_env.py
"""
import importlib
import platform
import sys

print(f"Python {sys.version.split()[0]} on {platform.system()} {platform.release()}")
ok = True
if sys.version_info < (3, 10):
    print("  [!] Python 3.10+ required (3.11 or 3.12 recommended)"); ok = False

for pkg, need, chapters in [
    ("torch", True, "all"), ("numpy", True, "all"), ("matplotlib", True, "figures"),
    ("pandas", True, "7, 12"), ("yaml", True, "12"), ("transformers", False, "10.6, 12-14"),
    ("peft", False, "12-14"), ("trl", False, "12, 14"), ("datasets", False, "12, 14"),
    ("bitsandbytes", False, "10.6, 12-14 (4-bit)"), ("accelerate", False, "12-14"), ("gradio", False, "12 demo"),
]:
    try:
        m = importlib.import_module(pkg)
        print(f"  [ok] {pkg:13s} {getattr(m, '__version__', ''):12s} (chapters {chapters})")
    except Exception as e:
        print(f"  [{'!!' if need else '--'}] {pkg:13s} missing{' — REQUIRED' if need else ''} (chapters {chapters})")
        ok = ok and not need

try:
    import torch
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        print(f"\nGPU: {p.name}  {p.total_memory / 1024**3:.1f} GB VRAM  compute capability {p.major}.{p.minor}")
        print(f"  bf16 supported: {torch.cuda.is_bf16_supported()}  (False -> scripts use fp16 automatically)")
        x = torch.randn(1024, 1024, device="cuda")
        print(f"  CUDA matmul test: {(x @ x).sum().item():.1f}  ✓")
        vram = p.total_memory / 1024**3
        rec = ("Qwen2.5-7B (qwen2.5-7b_12gb.yaml)" if vram >= 11 else
               "Qwen2.5-3B (qwen2.5-3b_8gb.yaml)" if vram >= 7.5 else "Qwen2.5-1.5B (qwen2.5-1.5b_quick.yaml)")
        print(f"  Recommended Chapter-12 config for your card: {rec}")
        try:
            import bitsandbytes as bnb  # noqa
            lin = bnb.nn.Linear4bit(64, 64, quant_type="nf4").cuda()
            lin(torch.randn(2, 64, device="cuda", dtype=torch.float16))
            print("  bitsandbytes 4-bit NF4 layer works  ✓")
        except Exception as e:
            print(f"  [!] bitsandbytes 4-bit test failed: {e}")
    else:
        print("\n[--] No CUDA GPU visible to PyTorch. Part I-II code still runs on CPU (slower);")
        print("     Chapters 10.6 and 12-14 need the GPU. Install the CUDA build of PyTorch (Appendix A).")
except ImportError:
    pass

print("\nAll required packages present." if ok else "\nInstall missing packages: pip install -r requirements.txt")
