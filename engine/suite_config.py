"""ACON ICML 2026, Appendix B.3. The published split files are authoritative for this run."""

import hashlib
import json
import os
import sys
from fetch_acon import ROOT, SOURCE, REVISION

os.environ.update(
    APPWORLD_ROOT=str(ROOT),
    TIKTOKEN_CACHE_DIR=str(ROOT / ".tokenizer-cache"),
    IPYTHONDIR=str(ROOT / ".ipython"),
    HF_HUB_DISABLE_TELEMETRY="1",
)
sys.path[:0] = [str(ROOT), str(SOURCE / "src"), str(SOURCE)]
EXP = SOURCE / "experiments"
BENCH = {"appworld": EXP / "appworld", "officebench": EXP / "officebench", "8qa": EXP / "smolagents"}
THRESHOLDS = {"appworld": (4096, 1024), "officebench": (4096, 512), "8qa": (2048, 400)}
STUDENTS = {"q8": "Qwen/Qwen3-8B", "q14": "Qwen/Qwen3-14B", "phi": "microsoft/phi-4"}
MAIN = [
    "full",
    "fifo",
    "retrieval",
    "h-lingua",
    "h-prompt",
    "h-ut",
    "h-co",
    "o-lingua",
    "o-prompt",
    "o-ut",
    "o-co",
]
ABLATE = [
    "h-ut-2048",
    "h-ut-8192",
    "o-ut-512",
    "o-ut-2048",
    "h-solo",
    "h-ut2",
    "both-prompt",
    "both-ut",
    "both-co",
]
MODEL = "gpt-6.1-terra"


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def save(p, x):
    p.parent.mkdir(parents=True, exist_ok=True)
    t = p.with_suffix(".part")
    t.write_text(json.dumps(x, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf8")
    t.replace(p)


def append(p, x):
    with p.open("a", encoding="utf8") as f:
        f.write(json.dumps(x, ensure_ascii=False, default=str) + "\n")


def rows(p):
    if p.exists():
        with p.open(encoding="utf8") as f:
            for line in f:
                if line.strip():
                    yield json.loads(line)


def verify():
    manifest = read(ROOT / "acon-tree.json")
    if manifest["sha"] != REVISION or manifest["truncated"]:
        raise ValueError("ACON manifest mismatch")
    n = 0
    for item in manifest["tree"]:
        if item["type"] != "blob":
            continue
        data = (SOURCE / item["path"]).read_bytes()
        if hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest() != item["sha"]:
            raise ValueError("ACON source changed: " + item["path"])
        n += 1
    return n


def split(b, kind):
    d = BENCH[b]
    if b == "appworld":
        from appworld import load_task_ids

        items = {t: {"id": t} for t in sorted(load_task_ids("train" if kind == "train" else "test_normal"))}
    elif b == "officebench":
        items = {}
        for task in (d / f"{kind}_tasks.txt").read_text().split():
            for p in sorted((d / "tasks" / task / "subtasks").glob("*.json")):
                sub = f"{task}_{p.stem}"
                items[sub] = {"id": sub, "task": task, "config": str(p)}
    else:
        items = {x["id"]: x for x in rows(d / f"data/nq_multi_8/{kind}.jsonl")}
        if any(len(x["answer"]) != 8 for x in items.values()):
            raise ValueError("Invalid 8QA gold")
    expected = {"appworld": (90, 168), "officebench": (97, 95), "8qa": (100, 100)}[b][kind == "test"]
    if len(items) != expected:
        raise ValueError(f"{b} {kind}: {len(items)} vs expected {expected}")
    return items


def template(b, side):
    name = (
        ("prompt_history" if b == "officebench" else "prompt_history_v2")
        if side == "h"
        else ("prompt_obs" if b == "8qa" else "prompt_user")
    )
    return (BENCH[b] / "prompts" / "context_opt" / (name + ".jinja")).read_text(encoding="utf8")


def compression(b, arm, model, smoke=False):
    if arm == "full":
        return None
    kind = "unified" if arm.startswith("both") else "obs" if arm.startswith("o-") else "history"
    h, o = THRESHOLDS[b]
    if arm in ABLATE and arm.split("-")[-1].isdecimal():
        if kind == "history":
            h = int(arm.split("-")[-1])
        else:
            o = int(arm.split("-")[-1])
    return dict(
        type=kind,
        model=model,
        compressor_type="full",
        history_summary_rule="reset",
        prompts=dict(
            prompt_system="system_prompt",
            prompt_history_user="prompt_history" if b == "officebench" else "prompt_history_v2",
            prompt_user="prompt_obs" if b == "8qa" else "prompt_user",
        ),
        history_summarization_threshold=1 if smoke else h,
        obs_summarization_threshold=1 if smoke else o,
        preserve_last_k_turns=5 if arm == "fifo" else 1,
        retrieve_turns=4,
        baseline_strategy={"fifo": "discard", "retrieval": "retrieve"}.get(arm, "none"),
        use_llmlingua=arm.endswith("lingua"),
    )
