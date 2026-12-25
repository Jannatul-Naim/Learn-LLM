"""Chapter 3 — Train a byte-level BPE tokenizer from scratch and study it.

Run:  python ch03_tokenization/train_bpe.py --vocab_size 1024
Saves checkpoints/bpe_1024.json (used by Chapter 7 to train our GPT).
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from llmbook.bpe import ByteBPE
from llmbook.utils import CKPT, load_shakespeare

ap = argparse.ArgumentParser()
ap.add_argument("--vocab_size", type=int, default=1024)
args = ap.parse_args()

text = load_shakespeare()
t0 = time.time()
tok = ByteBPE.train(text, args.vocab_size, verbose=True)
print(f"\nTrained {len(tok.merges)} merges in {time.time() - t0:.1f}s; vocab size = {tok.vocab_size}")

ids = tok.encode(text)
assert tok.decode(ids) == text, "round trip failed!"
print(f"Compression: {len(text.encode()):,} bytes -> {len(ids):,} tokens "
      f"({len(text.encode()) / len(ids):.2f} bytes/token)")

for s in ["To be, or not to be: that is the question.",
          "The transformer architecture uses self-attention.",
          "আমি বাংলায় কথা বলি",          # Bangla: unseen script -> falls back to raw bytes
          "<|user|>Hello<|end|>"]:
    ids = tok.encode(s)
    print(f"\n{s!r}\n  {len(ids)} tokens: {tok.token_strings(ids)}")

print("\nLongest tokens learned:", sorted(tok.vocab.values(), key=len)[-8:])

out = CKPT / f"bpe_{args.vocab_size}.json"
tok.save(out)
print(f"\nSaved tokenizer to {out}")
