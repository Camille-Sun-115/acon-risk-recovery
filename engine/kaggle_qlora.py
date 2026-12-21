"""Training only. Input data must be a reviewed, private train-split package."""

import argparse
import hashlib
import json
import math
import random
import time
from pathlib import Path


def read_data(path):
    packet = json.loads(path.read_text(encoding="utf-8"))
    key = packet.pop("sha256")
    digest = hashlib.sha256(json.dumps(packet, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    if digest != key or packet["meta"]["split"] != "train":
        raise ValueError("Invalid training data")
    return packet, key


def features(tok, records, limit):
    groups = {}
    truncated = skipped = 0
    for row in records:
        messages = row["messages"]
        if messages[-1]["role"] != "assistant":
            raise ValueError("No teacher target")
        prompt = tok.apply_chat_template(
            messages[:-1], tokenize=True, add_generation_prompt=True, enable_thinking=False
        )
        target = tok.encode(messages[-1]["content"], add_special_tokens=False) + [tok.eos_token_id]
        room = limit - len(target)
        if room < 128 or len(target) < 2:
            skipped += 1
            continue
        if len(prompt) > room:
            keep = room // 3
            prompt = prompt[:keep] + prompt[-(room - keep) :]
            truncated += 1
        groups.setdefault(row["task_id"], []).append((prompt, target))
    ids = sorted(groups)
    if len(ids) < 2:
        raise ValueError("Less than two usable tasks. Increase TrainCount or MAX_LEN.")
    random.Random(42).shuffle(ids)
    n = max(1, len(ids) // 5)

    def flatten(keys):
        return [x for k in keys for x in groups[k]]

    return flatten(ids[n:]), flatten(ids[:n]), ids[n:], ids[:n], truncated, skipped


def load_student(model_id):
    import torch
    from peft import prepare_model_for_kbit_training, get_peft_model, LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    if not torch.cuda.is_available():
        raise RuntimeError("Choose GPU T4 x2 in Kaggle settings.")
    print(torch.cuda.get_device_name(0), flush=True)
    cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=cfg,
        device_map={"": 0},
        torch_dtype=torch.float16,
        attn_implementation="sdpa",
        trust_remote_code=False,
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, gradient_checkpointing_kwargs={"use_reentrant": False})
    # Keep the large frozen embedding and output head in FP16. Train LoRA weights in FP32.
    model.get_input_embeddings().to(dtype=torch.float16)
    model.get_output_embeddings().to(dtype=torch.float16)
    conf = LoraConfig(
        task_type="CAUSAL_LM",
        r=16,
        lora_alpha=32,
        lora_dropout=0.0,
        bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, conf)
    model.print_trainable_parameters()
    return model, tok


def loss(model, example):
    import torch

    prefix, target = example
    device = model.device
    ids = torch.tensor([prefix + target[:-1]], device=device)
    labels = torch.tensor(target, device=device)
    # Qwen3 only projects hidden states needed to predict the final teacher reply.
    with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
        logits = model(input_ids=ids, use_cache=False, logits_to_keep=len(target)).logits[0]
        return torch.nn.functional.cross_entropy(logits.float(), labels)


def fit(model, train, valid, trial, out):
    import torch
    from transformers import get_linear_schedule_with_warmup

    def evaluate():
        model.eval()
        with torch.no_grad():
            values = [loss(model, x).item() for x in valid]
        if not all(map(math.isfinite, values)):
            raise ArithmeticError("Non-finite validation loss")
        return sum(values) / len(values)

    gpu = model.device.type == "cuda"
    if gpu:
        torch.cuda.reset_peak_memory_stats()
    before = evaluate()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=1e-4, weight_decay=0.01)
    epochs = 1 if trial else 3
    steps = epochs * math.ceil(len(train) / 4)
    sched = get_linear_schedule_with_warmup(opt, 0 if trial else math.ceil(0.05 * steps), steps)
    scaler = torch.amp.GradScaler("cuda", enabled=gpu, init_scale=1024.0)
    start = time.monotonic()
    updates = 0
    for epoch in range(epochs):
        model.train()
        random.Random(42 + epoch).shuffle(train)
        for i in range(0, len(train), 4):
            opt.zero_grad(set_to_none=True)
            group = train[i : i + 4]
            for x in group:
                value = loss(model, x) / len(group)
                if not torch.isfinite(value):
                    raise ArithmeticError("Non-finite train loss")
                scaler.scale(value).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            old = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            if scaler.get_scale() >= old:
                sched.step()
                updates += 1
            if i % 40 == 0:
                print("epoch", epoch + 1, "step", updates, "/", steps, flush=True)
        model.save_pretrained(out / "adapter", safe_serialization=True)
    if updates == 0:
        raise RuntimeError("No successful optimizer step")
    duration = time.monotonic() - start
    after = evaluate()
    return dict(
        loss_before=before,
        loss_after=after,
        updates=updates,
        epochs=epochs,
        train_seconds=duration,
        peak_GiB=torch.cuda.max_memory_allocated() / 2**30 if gpu else 0,
    )


def main():
    import torch
    import peft
    import transformers
    import bitsandbytes

    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument(
        "--model", choices=["Qwen/Qwen3-8B", "Qwen/Qwen3-4B", "Qwen/Qwen3-14B"], default="Qwen/Qwen3-8B"
    )
    parser.add_argument("--max-len", type=int, choices=[1024, 1536, 2048, 3072, 4096], default=2048)
    parser.add_argument("--trial", action="store_true")
    a = parser.parse_args()
    packet, key = read_data(a.data)
    name = f"{key[:16]}-{a.model.split('/')[-1]}-{a.max_len}-" + ("trial" if a.trial else "formal")
    out = Path("/kaggle/working") / name
    if (out / "acon_metrics.json").exists():
        raise SystemExit("Completed output already exists. Use a fresh session.")
    out.mkdir(parents=True, exist_ok=True)
    transformers.set_seed(42)
    model, tok = load_student(a.model)
    train, valid, tids, vids, trunc, skipped = features(tok, packet["records"], a.max_len)
    if a.trial:
        train, valid = train[:4], valid[:2]
    print("examples", len(train), len(valid), "cropped", trunc, "skipped", skipped, flush=True)
    stats = fit(model, train, valid, a.trial, out)
    stats.update(
        meta=packet["meta"],
        model=a.model,
        trial=a.trial,
        data_sha256=key,
        train_n=len(train),
        valid_n=len(valid),
        train_task_pool=tids,
        valid_task_pool=vids,
        max_len=a.max_len,
        truncated=trunc,
        skipped=skipped,
        model_revision=getattr(model.config, "_commit_hash", None),
        versions=dict(
            torch=torch.__version__,
            peft=peft.__version__,
            transformers=transformers.__version__,
            bitsandbytes=bitsandbytes.__version__,
        ),
    )
    (out / "acon_metrics.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf8")
    import shutil

    path = shutil.make_archive(str(out), "zip", root_dir=out)
    print("Download", path, flush=True)
    print("Held-out reply loss", stats["loss_before"], "->", stats["loss_after"], flush=True)


if __name__ == "__main__":
    main()
