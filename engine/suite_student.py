"""GPU-only two-stage LoRA training and inference. No remote training API."""

from contextlib import nullcontext
from suite_config import STUDENTS, rows, save, read


def variants(a):
    return list(STUDENTS) if a.student == "all" else [a.student]


def sides(b, key, role):
    if b == "appworld" and key == "q14" and role == "compressor":
        return ("h", "o", "h-plain", "o-plain")
    return ("h", "o")


def load_base(key):
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise SystemExit("Use a CUDA GPU with bfloat16 support. See GPU.md.")
    name = STUDENTS[key]
    tokenizer = AutoTokenizer.from_pretrained(name, trust_remote_code=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        name,
        torch_dtype=torch.bfloat16,
        device_map={"": 0},
        trust_remote_code=False,
        attn_implementation="sdpa",
    )
    return model, tokenizer


def prompt(tok, messages):
    return tok.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, enable_thinking=False
    )


def batch_item(tok, messages):
    prefix = prompt(tok, messages[:-1])
    target = tok.encode(messages[-1]["content"], add_special_tokens=False) + [tok.eos_token_id]
    if len(target) >= 10000:
        return None
    prefix = prefix[-(10000 - len(target)) :]
    return dict(
        input_ids=prefix + target,
        attention_mask=[1] * (len(prefix) + len(target)),
        labels=[-100] * len(prefix) + target,
    )


def fit(root, key, role):
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import TrainingArguments, Trainer, DataCollatorForSeq2Seq, set_seed
    from transformers.trainer_utils import get_last_checkpoint

    out = root / key / role
    if (out / "complete.json").exists():
        return
    if not (root / "manifest.json").is_file():
        raise SystemExit("Run -Stage export first for " + str(root))
    set_seed(42)
    model, tok = load_base(key)
    if role == "agent":
        if not (root / key / "compressor/complete.json").is_file():
            raise SystemExit("Train compressor first.")
        model = PeftModel.from_pretrained(model, str(root / key / "compressor")).merge_and_unload()
    ds = []
    for row in rows(root / (role + ".jsonl")):
        x = batch_item(tok, row["messages"])
        if x:
            ds.append(x)
    if not ds:
        raise SystemExit("No usable examples")
    model.config.use_cache = False
    cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.0,
        target_modules="all-linear",
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, cfg)
    model.enable_input_require_grads()
    args = TrainingArguments(
        output_dir=str(out),
        learning_rate=1e-4,
        num_train_epochs=3,
        warmup_ratio=0.05,
        weight_decay=0.01,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=4,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        bf16=model.device.type == "cuda",
        optim="adamw_torch",
        save_strategy="epoch",
        save_total_limit=2,
        logging_steps=5,
        report_to="none",
        seed=42,
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=ds,
        data_collator=DataCollatorForSeq2Seq(
            tokenizer=tok, padding=True, label_pad_token_id=-100, pad_to_multiple_of=8
        ),
    )
    last = get_last_checkpoint(str(out)) if out.is_dir() else None
    stats = trainer.train(resume_from_checkpoint=last)
    model.save_pretrained(str(out), safe_serialization=True)
    tok.save_pretrained(str(out))
    save(
        out / "complete.json", dict(role=role, base=STUDENTS[key], examples=len(ds), metrics=stats.metrics)
    )


def train(base, benches, a):
    import gc
    import torch

    for b in benches:
        for key in variants(a):
            for role in ("compressor", "agent"):
                for side in sides(b, key, role):
                    if a.role in (role, "both"):
                        fit(base / b / "sft" / side, key, role)
                        gc.collect()
                        torch.cuda.empty_cache()


def require_adapters(base, benches, a):
    for b in benches:
        for key in variants(a):
            for side in sides(b, key, "agent" if a.role == "agent" else "compressor"):
                root = base / b / "sft" / side / key
                for name in (
                    ["compressor"] if a.role == "compressor" or "plain" in side else ["compressor", "agent"]
                ):
                    if not (root / name / "complete.json").is_file():
                        raise SystemExit("Missing trained adapter: " + str(root / name))


class Predictor:
    def __init__(self, root, key, agent):
        from peft import PeftModel

        base, self.tok = load_base(key)
        self.model = PeftModel.from_pretrained(base, str(root / key / "compressor")).merge_and_unload()
        if agent:
            self.model = PeftModel.from_pretrained(self.model, str(root / key / "agent"))
        self.model.eval()
        self.agent = agent
        self.name = key + ("-agent" if agent else "-compressor")

    def handles(self, role):
        return self.agent or role == "compressor"

    def __call__(self, role, messages):
        import torch

        maxlen = self.model.config.max_position_embeddings
        ids = prompt(self.tok, messages)
        if len(ids) >= maxlen:
            raise RuntimeError("Student context overflow")
        x = torch.tensor([ids], device=self.model.device)
        switch = self.model.disable_adapter() if self.agent and role == "compressor" else nullcontext()
        with torch.inference_mode(), switch:
            y = self.model.generate(
                input_ids=x,
                attention_mask=torch.ones_like(x),
                do_sample=False,
                max_new_tokens=min(2048, maxlen - len(ids)),
                pad_token_id=self.tok.pad_token_id,
            )
        return self.tok.decode(y[0, len(ids) :], skip_special_tokens=True)


def evaluate_student(g, b, items):
    import gc
    import torch
    from suite_runtime import trajectory

    a = g.args
    for key in variants(a):
        for role in ("compressor", "agent"):
            for side in sides(b, key, role):
                if a.role not in (role, "both"):
                    continue
                root = g.base / b / "sft" / side
                manifest = read(root / "manifest.json")
                rules = manifest["guide"]
                g.local_predict = Predictor(root, key, role == "agent")
                try:
                    for item in list(items.values())[: a.limit or None]:
                        for arm in ["full", manifest["arm"]] if role == "agent" else [manifest["arm"]]:
                            folder = f"{key}-{role}-{side}-{arm}"
                            trajectory(g, b, "test", item, arm, folder, {} if arm == "full" else rules)
                finally:
                    g.local_predict = None
                    gc.collect()
                    torch.cuda.empty_cache()
