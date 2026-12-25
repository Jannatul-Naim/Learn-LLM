"""Small helpers shared by all chapters."""
from __future__ import annotations

import os
import random
import sys
import time
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
CKPT = ROOT / "checkpoints"
CKPT.mkdir(exist_ok=True)

SHAKESPEARE_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"


def seed_everything(seed: int = 1337):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def amp_dtype(device: str):
    """bfloat16 on Ampere+ (RTX 30xx/40xx/50xx), float16 on older GPUs, none on CPU."""
    if device == "cuda":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return None


def load_shakespeare() -> str:
    path = DATA / "tinyshakespeare.txt"
    if not path.exists():
        DATA.mkdir(exist_ok=True)
        print(f"Downloading Tiny Shakespeare to {path} ...")
        urlretrieve(SHAKESPEARE_URL, path)
    return path.read_text(encoding="utf-8")


class Timer:
    def __enter__(self):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self.t = time.perf_counter()
        return self

    def __exit__(self, *a):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self.elapsed = time.perf_counter() - self.t


def fmt_bytes(n: float) -> str:
    for unit in ["B", "KB", "MB", "GB", "TB"]:
        if abs(n) < 1024:
            return f"{n:.2f} {unit}"
        n /= 1024
    return f"{n:.2f} PB"


def banner(title: str):
    line = "=" * max(60, len(title) + 4)
    print(f"\n{line}\n  {title}\n{line}")


if os.name == "nt":  # make Windows consoles print unicode
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
