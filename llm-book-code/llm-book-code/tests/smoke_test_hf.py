"""Offline smoke test for the Hugging Face pipeline (Chapters 12-13) on a TINY random model (CPU, ~1 minute).

    python tests/smoke_test_hf.py

It doesn't produce a useful model. It only checks that your install and every script
(prepare -> train -> evaluate -> merge -> chat) in ch12/ch13 run end to end before you spend
GPU time. No internet or GPU needed.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
TMP = ROOT / "outputs" / "_smoke_hf"
TINY = TMP / "tiny-model"

CHATML = (
    "{% for message in messages %}"
    "{{ '<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>' + '\n' }}"
    "{% endfor %}"
    "{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}"
)


def build_tiny_model():
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers, decoders
    from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

    import pandas as pd
    df = pd.read_csv(ROOT / "data/novamart_support.csv")
    corpus = list(df["question"]) + list(df["answer"])

    tk = Tokenizer(models.BPE(unk_token="<unk>"))
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tk.decoder = decoders.ByteLevel()
    special = ["<unk>", "<|endoftext|>", "<|im_start|>", "<|im_end|>"]
    tk.train_from_iterator(corpus * 3, trainers.BpeTrainer(vocab_size=600, special_tokens=special,
                           initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    tok = PreTrainedTokenizerFast(tokenizer_object=tk, unk_token="<unk>", pad_token="<|endoftext|>",
                                  eos_token="<|im_end|>", bos_token=None)
    tok.chat_template = CHATML

    cfg = Qwen2Config(vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=512,
                      eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id, tie_word_embeddings=True)
    Qwen2ForCausalLM(cfg).save_pretrained(TINY)
    tok.save_pretrained(TINY)


def run(*args):
    print("\n$ python", " ".join(args))
    subprocess.run([sys.executable, *args], cwd=ROOT, check=True)


def main():
    TMP.mkdir(parents=True, exist_ok=True)
    build_tiny_model()

    cfg = yaml.safe_load((ROOT / "ch12_qlora_custom_dataset/configs/qwen2.5-1.5b_quick.yaml").read_text())
    cfg["model"]["base_model"] = str(TINY)
    cfg["data"]["processed_dir"] = str(TMP / "data")
    cfg["training"].update(output_dir=str(TMP / "adapter"), per_device_train_batch_size=2,
                           gradient_accumulation_steps=1, eval_strategy="steps", eval_steps=2, save_steps=2, logging_steps=1,
                           max_length=256)
    cfg["evaluation"].update(results_dir=str(TMP / "eval"), max_new_tokens=16)
    cfg["export"]["merged_dir"] = str(TMP / "merged")
    smoke_cfg = TMP / "smoke.yaml"
    smoke_cfg.write_text(yaml.safe_dump(cfg))

    c = str(smoke_cfg)
    D = "ch12_qlora_custom_dataset/"
    run(D + "prepare_data.py", "--config", c)
    run(D + "train_qlora.py", "--config", c, "--max_steps", "4")
    run(D + "evaluate.py", "--config", c, "--limit", "2")
    run("ch13_evaluation_deployment/merge_and_export.py", "--config", c)
    run(D + "chat.py", "--config", c, "--merged", str(TMP / "merged"), "--question", "Can I pay with bKash?",
        "--max_new_tokens", "10")
    print("\n✅ Smoke test passed — every stage ran. Now train for real on a GPU.")


if __name__ == "__main__":
    main()
