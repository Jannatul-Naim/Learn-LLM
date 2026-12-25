"""Chapter 11 — Fine-tune our Shakespeare GPT into a customer-support bot, three ways, from scratch:

  full   : every weight trainable
  lora   : frozen fp32 base + LoRA adapters (our LoRALinear)
  qlora  : frozen 4-bit NF4 base (our NF4Linear) + LoRA adapters   <- QLoRA, no libraries

Data: data/novamart_support.csv (question, answer), formatted as
      <|user|>question<|end|><|assistant|>answer<|end|>
Loss is computed only on the answer tokens (completion-only loss, Ch. 12.2).

Run (after Chapter 7):  python ch11_lora_from_scratch/finetune_lora_qlora.py --mode all
"""
import argparse
import copy
import csv
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from llmbook.bpe import ByteBPE
from llmbook.lora import LoRALinear, NF4Linear, count_trainable, inject_lora, lora_state_dict
from llmbook.model import load_checkpoint
from llmbook.utils import CKPT, DATA, get_device, seed_everything

ap = argparse.ArgumentParser()
ap.add_argument("--mode", choices=["full", "lora", "qlora", "all"], default="all")
ap.add_argument("--steps", type=int, default=300)
ap.add_argument("--r", type=int, default=8)
ap.add_argument("--alpha", type=float, default=16)
args = ap.parse_args()

device = get_device()
seed_everything(0)
base, ckpt = load_checkpoint(CKPT / "gpt_shakespeare.pt", device)
tok = ByteBPE.load(ckpt["tokenizer"])
U, A, E = tok.special_to_id["<|user|>"], tok.special_to_id["<|assistant|>"], tok.special_to_id["<|end|>"]
T = base.cfg.block_size

rows = list(csv.DictReader(open(DATA / "novamart_support.csv", encoding="utf-8")))
random.Random(0).shuffle(rows)
test_rows, train_rows = rows[:8], rows[8:]


def encode(q, a=None):
    prompt = [U] + tok.encode(q, allow_special=False) + [E, A]
    if a is None:
        return prompt
    answer = tok.encode(a, allow_special=False) + [E]
    ids = (prompt + answer)[: T + 1]
    mask = ([0] * len(prompt) + [1] * len(answer))[: T + 1]
    return ids, mask


def make_batch(rs):
    seqs = [encode(r["question"], r["answer"]) for r in rs]
    L = max(len(s) for s, _ in seqs)
    x = torch.full((len(rs), L - 1), E); y = torch.full((len(rs), L - 1), E); m = torch.zeros(len(rs), L - 1)
    for i, (s, mk) in enumerate(seqs):
        s, mk = torch.tensor(s), torch.tensor(mk)
        x[i, :len(s) - 1], y[i, :len(s) - 1], m[i, :len(s) - 1] = s[:-1], s[1:], mk[1:]
    return x.to(device), y.to(device), m.to(device)


@torch.no_grad()
def eval_loss(model, rs):
    model.eval()
    x, y, m = make_batch(rs)
    return model(x, y, loss_mask=m)[1].item()


@torch.no_grad()
def answer(model, q, n=60):
    ids = torch.tensor([encode(q)], device=device)
    out = model.generate(ids, n, temperature=0, eos_id=E)[0, ids.shape[1]:].tolist()
    return tok.decode([t for t in out if t != E]).strip()


def model_bytes(model):
    total = 0
    for mod in model.modules():
        if isinstance(mod, NF4Linear):
            total += mod.storage_bytes()
    for name, p in model.named_parameters():
        total += p.numel() * p.element_size()
    for name, b in model.named_buffers():
        if "rope" not in name and not any(k in name for k in ("packed", "absmax", "codebook")):
            total += b.numel() * b.element_size()
    return total


def train(mode):
    seed_everything(0)
    model = copy.deepcopy(base)
    if mode == "lora":
        inject_lora(model, r=args.r, alpha=args.alpha)
        lr = 2e-3
    elif mode == "qlora":
        inject_lora(model, r=args.r, alpha=args.alpha, quantize_base=True)
        lr = 2e-3
    else:
        lr = 3e-4                                   # full FT needs a much smaller LR
    trainable, _ = count_trainable(model)
    total = sum(p.numel() for p in base.parameters())     # size of the ORIGINAL model
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.0)
    before = eval_loss(model, test_rows)
    t0 = time.time()
    for step in range(args.steps):
        model.train()
        x, y, m = make_batch(random.sample(train_rows, 16))
        _, loss = model(x, y, loss_mask=m)
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 100 == 0:
            print(f"  [{mode}] step {step:4d} train loss {loss.item():.3f}")
    res = dict(mode=mode, trainable=trainable, total=total, train=eval_loss(model, train_rows),
               test_before=before, test=eval_loss(model, test_rows), sec=time.time() - t0,
               mb=model_bytes(model) / 1024**2)
    return model, res


results, models = [], {}
for mode in (["full", "lora", "qlora"] if args.mode == "all" else [args.mode]):
    print(f"\n=== {mode} ===")
    m, r = train(mode)
    models[mode] = m
    results.append(r)

print(f"\n{'mode':6s} {'trainable':>10s} {'% of total':>10s} {'model MB':>9s} {'train loss':>10s} "
      f"{'test loss (before→after)':>25s} {'time':>6s}")
for r in results:
    print(f"{r['mode']:6s} {r['trainable']:10,d} {r['trainable'] / r['total']:10.2%} {r['mb']:9.2f} "
          f"{r['train']:10.3f} {r['test_before']:12.3f} → {r['test']:6.3f} {r['sec']:5.0f}s")

q = train_rows[0]["question"]
print(f"\nQ (seen in training): {q}\n  reference : {train_rows[0]['answer']}")
print(f"  base GPT  : {answer(base, q)}")
for mode, m in models.items():
    print(f"  {mode:9s} : {answer(m, q)}")
q = test_rows[0]["question"]
print(f"\nQ (held out): {q}\n  reference : {test_rows[0]['answer']}")
for mode, m in models.items():
    print(f"  {mode:9s} : {answer(m, q)}")

if "lora" in models:
    m = models["lora"]
    x, _, _ = make_batch(test_rows[:2])
    with torch.no_grad():
        m.eval(); before = m(x, x)[0]
        for mod in m.modules():
            if isinstance(mod, LoRALinear):
                mod.merge()
        after = m(x, x)[0]
    print(f"\nMerging LoRA into W: max output difference = {(before - after).abs().max().item():.2e} (zero inference overhead)")
    torch.save(lora_state_dict(models["lora"]), CKPT / "novamart_lora_adapter.pt")
    n = sum(v.numel() for v in lora_state_dict(models["lora"]).values())
    print(f"Adapter file holds {n:,} numbers ({n * 4 / 1024:.0f} KB) vs full model {results[0]['total'] * 4 / 1024**2:.1f} MB")
