"""Chapter 14 — Direct Preference Optimization (DPO) from scratch on our own GPT.

Given a prompt x, a preferred answer y_w and a rejected answer y_l:

  L_DPO = -log σ( β [ (log π(y_w|x) - log π_ref(y_w|x)) - (log π(y_l|x) - log π_ref(y_l|x)) ] )

π is the policy we train (SFT model + new LoRA adapters), π_ref is the frozen SFT model.
The implicit reward of an answer is r(x,y) = β (log π(y|x) - log π_ref(y|x)).

Pipeline:
  1. rebuild the SFT model from Chapter 11's LoRA adapter (merge it in)  -> π_ref
  2. preferences: chosen = the correct answer; rejected = the answer to a DIFFERENT question
     or a rude reply
  3. train new LoRA adapters with the DPO loss, watch reward margins & accuracy on pairs with
     NEW rejected answers (other wrong answers, other rude phrases) the model never saw —
     did it learn the preference, or just memorize strings?
  (A 3M-parameter model can't answer unseen questions at all, so we evaluate on the training
   questions. With a real LLM — train_dpo_trl.py — you evaluate on unseen prompts.)

Run (after Chapters 7 and 11):  python ch14_alignment_dpo/dpo_from_scratch.py
"""
import copy
import csv
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn.functional as F

from llmbook.bpe import ByteBPE
from llmbook.lora import inject_lora, merge_and_unload
from llmbook.model import load_checkpoint
from llmbook.utils import CKPT, DATA, get_device, seed_everything

BETA, STEPS, LR = 0.1, 150, 5e-4
device = get_device()
seed_everything(0)

# ---- 1. reference model = base + merged SFT adapter -------------------------------
base, ckpt = load_checkpoint(CKPT / "gpt_shakespeare.pt", device)
tok = ByteBPE.load(ckpt["tokenizer"])
U, A, E = (tok.special_to_id[s] for s in ("<|user|>", "<|assistant|>", "<|end|>"))
adapter_path = CKPT / "novamart_lora_adapter.pt"
if not adapter_path.exists():
    sys.exit("Run ch11_lora_from_scratch/finetune_lora_qlora.py first (it saves the SFT adapter).")
sft = inject_lora(copy.deepcopy(base), r=8, alpha=16)
sft.load_state_dict(torch.load(adapter_path, map_location=device), strict=False)
ref = merge_and_unload(sft).eval()          # plain GPT again, with SFT knowledge folded into W
for p in ref.parameters():
    p.requires_grad = False

policy = inject_lora(copy.deepcopy(ref), r=8, alpha=16, dropout=0.0)   # new adapters on top of SFT

# ---- 2. preference pairs -----------------------------------------------------------
rows = list(csv.DictReader(open(DATA / "novamart_support.csv", encoding="utf-8")))
random.Random(0).shuffle(rows)
test_rows, train_rows = rows[:8], rows[8:]
RUDE_TRAIN = ["Figure it out yourself.", "Not my problem.", "Read the website.", "I don't care, ask someone else."]
RUDE_TEST = ["Stop bothering me.", "Why would I know that?", "Go away and google it.", "That's your problem, not ours."]


def pairs(rs, rng, rude, n_wrong=1):
    out = []
    for r in rs:
        for o in rng.sample([o for o in rows if o is not r], n_wrong):
            out.append((r["question"], r["answer"], o["answer"]))   # wrong / irrelevant answer
        out.append((r["question"], r["answer"], rng.choice(rude)))    # rude answer
    return out


train_pairs = pairs(train_rows, random.Random(1), RUDE_TRAIN)
test_pairs = [p for p in pairs(train_rows, random.Random(99), RUDE_TEST, n_wrong=2)
              if p not in train_pairs][:60]                          # unseen rejected answers
T = base.cfg.block_size


def seq_logprob(model, prompt, answer):
    """Sum of log-probabilities of the answer tokens given the prompt: log π(y|x)."""
    p = [U] + tok.encode(prompt, allow_special=False) + [E, A]
    a = tok.encode(answer, allow_special=False) + [E]
    ids = torch.tensor([(p + a)[:T + 1]], device=device)
    logits, _ = model(ids[:, :-1], targets=ids[:, 1:])
    logp = F.log_softmax(logits.float(), -1).gather(-1, ids[:, 1:].unsqueeze(-1)).squeeze(-1)
    return logp[0, len(p) - 1:].sum()                 # only the answer positions


def dpo_batch(model, batch):
    losses, margins, acc = [], [], []
    for x, yw, yl in batch:
        with torch.no_grad():
            ref_w, ref_l = seq_logprob(ref, x, yw), seq_logprob(ref, x, yl)
        pi_w, pi_l = seq_logprob(model, x, yw), seq_logprob(model, x, yl)
        r_w, r_l = BETA * (pi_w - ref_w), BETA * (pi_l - ref_l)       # implicit rewards
        losses.append(-F.logsigmoid(r_w - r_l))
        margins.append((r_w - r_l).item())
        acc.append(float(r_w > r_l))
    return torch.stack(losses).mean(), sum(margins) / len(margins), sum(acc) / len(acc)


@torch.no_grad()
def evaluate(model):
    model.eval()
    l, m, a = dpo_batch(model, test_pairs)
    # absolute preference: does the model itself rank chosen above rejected?
    raw = sum(float(seq_logprob(model, x, w) > seq_logprob(model, x, r)) for x, w, r in test_pairs) / len(test_pairs)
    return l.item(), m, a, raw


l, m, a, raw = evaluate(policy)
print(f"before DPO: loss {l:.3f} (= log 2 = {torch.log(torch.tensor(2.)).item():.3f}), "
      f"margin {m:+.3f}, reward acc {a:.0%}, model prefers chosen {raw:.0%}")
opt = torch.optim.AdamW([p for p in policy.parameters() if p.requires_grad], lr=LR)
for step in range(1, STEPS + 1):
    policy.train()
    loss, margin, acc = dpo_batch(policy, random.sample(train_pairs, 8))
    opt.zero_grad(); loss.backward(); opt.step()
    if step % 50 == 0:
        l, m, a, raw = evaluate(policy)
        print(f"step {step:4d}: train loss {loss.item():.3f} | held-out loss {l:.3f}, margin {m:+.3f}, "
              f"reward acc {a:.0%}, model prefers chosen {raw:.0%}")

print("\nThe policy learned to raise the likelihood of helpful, relevant answers relative to the SFT model,")
print("without a separate reward model or RL loop — that's DPO's key idea.")
