"""Offline CPU integration test. Uses random tiny weights, never downloads a model."""

from unittest.mock import patch
from pathlib import Path
import tempfile
from suite_config import ROOT, save, append, read
from suite_student import fit, Predictor
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast


def tiny(_):
    torch.manual_seed(42)
    tk = Tokenizer(
        models.WordLevel(
            {"[PAD]": 0, "[UNK]": 1, "[EOS]": 2, "keep": 3, "ID": 4, "assistant": 5, "user": 6},
            unk_token="[UNK]",
        )
    )
    tk.pre_tokenizer = pre_tokenizers.Whitespace()
    tok = PreTrainedTokenizerFast(
        tokenizer_object=tk, pad_token="[PAD]", unk_token="[UNK]", eos_token="[EOS]"
    )
    tok.chat_template = "{% for m in messages %}{{ m['role'] }} {{ m['content'] }} {% endfor %}assistant "
    model = LlamaForCausalLM(
        LlamaConfig(
            vocab_size=7,
            hidden_size=32,
            intermediate_size=48,
            num_attention_heads=2,
            num_hidden_layers=1,
            num_key_value_heads=2,
            max_position_embeddings=32,
            eos_token_id=2,
            pad_token_id=0,
        )
    )
    return model, tok


if __name__ == "__main__":
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp, patch("suite_student.load_base", side_effect=tiny):
        root = Path(tmp)
        save(root / "manifest.json", {"fixture": True})
        messages = [dict(role="user", content="keep"), dict(role="assistant", content="ID")]
        for role in ("compressor", "agent"):
            for _ in range(4):
                append(root / (role + ".jsonl"), dict(messages=messages))
            fit(root, "q8", role)
            assert read(root / "q8" / role / "complete.json")["examples"] == 4
        engine = Predictor(root, "q8", True)
        for role in ("compressor", "agent"):
            assert isinstance(engine(role, messages[:-1]), str)
        print("PASS: two tiny CPU LoRA runs, merge/reload, both inference roles. No benchmark scores.")
