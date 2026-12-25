"""Chapter 7 — Pre-train our GPT on Tiny Shakespeare (BPE tokens), with every modern trick:
AdamW (decoupled weight decay), linear warmup + cosine decay, gradient clipping,
mixed precision (bf16/fp16), gradient accumulation, periodic evaluation, best-checkpointing.

  python ch07_train_gpt/train.py                  # default preset: ~10M params, RTX 3060/4060 ≈ 10 min
  python ch07_train_gpt/train.py --preset large   # ~30M params, ≈ 30 min on 8-12 GB GPU
  python ch07_train_gpt/train.py --preset cpu     # small, for laptops without a GPU (≈ 10-20 min)

Output: checkpoints/gpt_shakespeare.pt  (used by Chapters 10 and 11)
"""
import argparse
import csv
import math
import sys
import time
from contextlib import nullcontext
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from llmbook.bpe import ByteBPE
from llmbook.model import GPT, GPTConfig, save_checkpoint
from llmbook.utils import CKPT, amp_dtype, get_device, load_shakespeare, seed_everything

PRESETS = {
    #            layers heads kv  emb  block batch accum iters   lr
    "cpu":     dict(n_layer=4, n_head=4, n_kv_head=2, n_embd=256, block_size=128, batch_size=32, grad_accum=1, max_iters=1500, lr=1e-3),
    "default": dict(n_layer=6, n_head=6, n_kv_head=2, n_embd=384, block_size=256, batch_size=64, grad_accum=1, max_iters=5000, lr=1e-3),
    "large":   dict(n_layer=8, n_head=8, n_kv_head=2, n_embd=640, block_size=512, batch_size=32, grad_accum=2, max_iters=6000, lr=6e-4),
}

ap = argparse.ArgumentParser()
ap.add_argument("--preset", choices=PRESETS, default=None, help="default: 'default' on GPU, 'cpu' otherwise")
ap.add_argument("--max_iters", type=int)
ap.add_argument("--eval_interval", type=int, default=250)
ap.add_argument("--dropout", type=float, default=0.1)
ap.add_argument("--compile", action="store_true", help="torch.compile (Linux; needs triton)")
ap.add_argument("--out", default=str(CKPT / "gpt_shakespeare.pt"))
args = ap.parse_args()

device = get_device()
P = dict(PRESETS[args.preset or ("default" if device == "cuda" else "cpu")])
if args.max_iters:
    P["max_iters"] = args.max_iters
seed_everything(1337)
print(f"device={device}  preset={args.preset or 'auto'}  {P}")

# ---------------------------------------------------------------- data
tok_path = CKPT / "bpe_1024.json"
text = load_shakespeare()
if tok_path.exists():
    tok = ByteBPE.load(tok_path)
else:
    print("Training BPE tokenizer (Chapter 3) ...")
    tok = ByteBPE.train(text, 1024)
    tok.save(tok_path)
ids = np.array(tok.encode(text), dtype=np.uint16)
n = int(0.9 * len(ids))
train_ids, val_ids = torch.from_numpy(ids[:n].astype(np.int64)), torch.from_numpy(ids[n:].astype(np.int64))
print(f"tokens: train {len(train_ids):,}  val {len(val_ids):,}")


def get_batch(split):
    data = train_ids if split == "train" else val_ids
    ix = torch.randint(len(data) - P["block_size"] - 1, (P["batch_size"],))
    x = torch.stack([data[i:i + P["block_size"]] for i in ix])
    y = torch.stack([data[i + 1:i + 1 + P["block_size"]] for i in ix])   # targets = inputs shifted by 1
    if device == "cuda":
        return x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)
    return x.to(device), y.to(device)


# ---------------------------------------------------------------- model
cfg = GPTConfig(vocab_size=tok.vocab_size, block_size=P["block_size"], n_layer=P["n_layer"],
                n_head=P["n_head"], n_kv_head=P["n_kv_head"], n_embd=P["n_embd"], dropout=args.dropout)
model = GPT(cfg).to(device)
print(f"parameters: {model.num_params(False) / 1e6:.2f}M total, {model.num_params() / 1e6:.2f}M non-embedding")

# Weight decay only on matrices (not on norms' gains) — Chapter 8.2
decay = [p for n, p in model.named_parameters() if p.dim() >= 2]
no_decay = [p for n, p in model.named_parameters() if p.dim() < 2]
opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1},
                         {"params": no_decay, "weight_decay": 0.0}],
                        lr=P["lr"], betas=(0.9, 0.95), fused=(device == "cuda"))

dtype = amp_dtype(device)
ctx = torch.autocast(device_type="cuda", dtype=dtype) if dtype else nullcontext()
scaler = torch.amp.GradScaler("cuda", enabled=(dtype == torch.float16))   # only fp16 needs loss scaling
train_model = torch.compile(model) if args.compile else model

warmup = max(1, P["max_iters"] // 20)


def lr_at(it):
    """Linear warmup, then cosine decay to 10% of peak (Chapter 8.3)."""
    if it < warmup:
        return P["lr"] * (it + 1) / warmup
    progress = (it - warmup) / max(1, P["max_iters"] - warmup)
    return P["lr"] * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress)))


@torch.no_grad()
def estimate_loss(iters=50):
    model.eval()
    out = {}
    for split in ["train", "val"]:
        losses = torch.zeros(iters)
        for k in range(iters):
            x, y = get_batch(split)
            with ctx:
                _, loss = model(x, y)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out


log_path = Path(args.out).with_suffix(".csv")
log_file = open(log_path, "w", newline="")
log = csv.writer(log_file)
log.writerow(["iter", "train_loss", "val_loss", "lr"])
best_val, t0 = float("inf"), time.time()
x, y = get_batch("train")
for it in range(P["max_iters"] + 1):
    for g in opt.param_groups:
        g["lr"] = lr_at(it)

    if it % args.eval_interval == 0 or it == P["max_iters"]:
        L = estimate_loss()
        log.writerow([it, round(L["train"], 4), round(L["val"], 4), lr_at(it)])
        log_file.flush()
        flag = ""
        if L["val"] < best_val:
            best_val = L["val"]
            save_checkpoint(model, args.out, {"tokenizer": str(tok_path), "val_loss": best_val, "iter": it})
            flag = "  (saved)"
        print(f"iter {it:5d} | train {L['train']:.4f} | val {L['val']:.4f} | ppl {math.exp(L['val']):7.2f} "
              f"| lr {lr_at(it):.2e} | {time.time() - t0:6.0f}s{flag}")
    if it == P["max_iters"]:
        break

    for micro in range(P["grad_accum"]):          # gradient accumulation (Chapter 8.5)
        with ctx:
            _, loss = train_model(x, y)
            loss = loss / P["grad_accum"]
        x, y = get_batch("train")                   # prefetch next batch while GPU works
        scaler.scale(loss).backward()
    scaler.unscale_(opt)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)   # gradient clipping
    scaler.step(opt)
    scaler.update()
    opt.zero_grad(set_to_none=True)

log_file.close()
print(f"\nBest val loss {best_val:.4f} (perplexity {math.exp(best_val):.2f}). Checkpoint: {args.out}")
if device == "cuda":
    print(f"Peak GPU memory: {torch.cuda.max_memory_allocated() / 1024**3:.2f} GB")

# Sample from the best checkpoint
from llmbook.model import load_checkpoint
best, _ = load_checkpoint(args.out, device)
prompt = torch.tensor([tok.encode("ROMEO:\n")], device=device)
print("\n--- sample ---\n" + tok.decode(best.generate(prompt, 200, temperature=0.8, top_k=50)[0].tolist()))

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    df = pd.read_csv(log_path)
    plt.figure(figsize=(7, 3.5))
    plt.plot(df.iter, df.train_loss, label="train"); plt.plot(df.iter, df.val_loss, label="val")
    plt.xlabel("iteration"); plt.ylabel("cross-entropy (nats/token)"); plt.legend(); plt.grid(alpha=.3)
    plt.title("Pre-training our GPT on Tiny Shakespeare")
    plt.tight_layout(); plt.savefig(Path(args.out).with_suffix(".png"), dpi=150)
except Exception as e:
    print("plot skipped:", e)
