"""Byte-level Byte-Pair-Encoding tokenizer from scratch (Chapter 3).

The same algorithm (with bigger vocabularies and more careful pre-tokenization)
is used by GPT-2/3/4, Llama 3 and Qwen.

    tok = ByteBPE.train(text, vocab_size=1024)
    ids = tok.encode("Hello world")
    tok.decode(ids)
"""
from __future__ import annotations

import json
import re
from collections import Counter

# GPT-2-style pre-tokenizer: split into words, numbers, punctuation and whitespace runs
# so merges never cross word boundaries (e.g. "dog." never becomes one token).
PRETOKEN_RE = re.compile(r"""'s|'t|'re|'ve|'m|'ll|'d| ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+""")

SPECIAL_TOKENS = ["<|endoftext|>", "<|user|>", "<|assistant|>", "<|end|>"]


def get_pair_counts(word_freqs: dict[tuple[int, ...], int]) -> Counter:
    pairs = Counter()
    for word, freq in word_freqs.items():
        for a, b in zip(word, word[1:]):
            pairs[(a, b)] += freq
    return pairs


def merge_word(word: tuple[int, ...], pair: tuple[int, int], new_id: int) -> tuple[int, ...]:
    out, i = [], 0
    while i < len(word):
        if i < len(word) - 1 and word[i] == pair[0] and word[i + 1] == pair[1]:
            out.append(new_id)
            i += 2
        else:
            out.append(word[i])
            i += 1
    return tuple(out)


class ByteBPE:
    def __init__(self, merges: list[tuple[int, int]], special_tokens=None):
        self.merges = merges                                   # ordered: rank = priority
        self.ranks = {pair: i for i, pair in enumerate(merges)}
        self.vocab = {i: bytes([i]) for i in range(256)}       # base vocab = all 256 bytes
        for i, (a, b) in enumerate(merges):
            self.vocab[256 + i] = self.vocab[a] + self.vocab[b]
        self.special_tokens = list(special_tokens or SPECIAL_TOKENS)
        base = 256 + len(merges)
        self.special_to_id = {s: base + i for i, s in enumerate(self.special_tokens)}
        self.id_to_special = {v: k for k, v in self.special_to_id.items()}
        self._cache: dict[str, list[int]] = {}

    @property
    def vocab_size(self) -> int:
        return 256 + len(self.merges) + len(self.special_tokens)

    # ---------------------------------------------------------------- training
    @classmethod
    def train(cls, text: str, vocab_size: int, verbose: bool = False, special_tokens=None):
        special_tokens = list(special_tokens or SPECIAL_TOKENS)
        n_merges = vocab_size - 256 - len(special_tokens)
        assert n_merges >= 0
        # Count each distinct pre-token once (huge speed-up vs. scanning raw text)
        word_freqs = Counter(tuple(w.encode("utf-8")) for w in PRETOKEN_RE.findall(text))
        merges = []
        for step in range(n_merges):
            pairs = get_pair_counts(word_freqs)
            if not pairs:
                break
            best = max(pairs, key=pairs.get)
            new_id = 256 + step
            merges.append(best)
            new_freqs = Counter()
            for word, f in word_freqs.items():
                new_freqs[merge_word(word, best, new_id) if len(word) > 1 else word] += f
            word_freqs = new_freqs
            if verbose and (step < 10 or step % 100 == 0):
                tmp = cls(merges, special_tokens)
                print(f"merge {step:4d}: {tmp.vocab[best[0]]!r} + {tmp.vocab[best[1]]!r} "
                      f"-> {tmp.vocab[new_id]!r}  (count {pairs[best]})")
        return cls(merges, special_tokens)

    # ---------------------------------------------------------------- encoding
    def _encode_word(self, word: str) -> list[int]:
        if word in self._cache:
            return self._cache[word]
        ids = list(word.encode("utf-8"))
        while len(ids) >= 2:
            # apply the earliest-learned merge available (lowest rank)
            pairs = [(self.ranks.get(p, 1 << 30), i) for i, p in enumerate(zip(ids, ids[1:]))]
            rank, i = min(pairs)
            if rank == 1 << 30:
                break
            ids[i:i + 2] = [256 + rank]
        self._cache[word] = ids
        return ids

    def encode(self, text: str, allow_special: bool = True) -> list[int]:
        out = []
        if allow_special and self.special_tokens:
            pattern = "(" + "|".join(re.escape(s) for s in self.special_tokens) + ")"
            chunks = re.split(pattern, text)
        else:
            chunks = [text]
        for chunk in chunks:
            if chunk in self.special_to_id:
                out.append(self.special_to_id[chunk])
            elif chunk:
                for w in PRETOKEN_RE.findall(chunk):
                    out.extend(self._encode_word(w))
        return out

    def decode(self, ids) -> str:
        parts = []
        for i in ids:
            i = int(i)
            parts.append(self.id_to_special[i].encode() if i in self.id_to_special else self.vocab[i])
        return b"".join(parts).decode("utf-8", errors="replace")

    def token_strings(self, ids) -> list[str]:
        """Human-readable pieces. Partial UTF-8 bytes are shown as <0xE0> etc."""
        out = []
        for i in ids:
            i = int(i)
            if i in self.id_to_special:
                out.append(self.id_to_special[i])
                continue
            b = self.vocab[i]
            try:
                out.append(b.decode("utf-8"))
            except UnicodeDecodeError:
                out.append("".join(f"<0x{x:02X}>" for x in b))
        return out

    # ---------------------------------------------------------------- save / load
    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"merges": self.merges, "special_tokens": self.special_tokens}, f)

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        return cls([tuple(m) for m in d["merges"]], d["special_tokens"])
