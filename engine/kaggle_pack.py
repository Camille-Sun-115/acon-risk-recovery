"""Local-only transfer to a private Kaggle notebook. No upload or API calls."""

import argparse
import csv
import hashlib
import json
import re
from collections import Counter
from suite_config import ROOT, REVISION, BENCH, read, rows, save, split


def sample_ids(items, count):
    ordered = sorted(items, key=lambda tid: hashlib.sha256(("acon42/" + tid).encode()).hexdigest())
    return ordered[: count or None]


def digest(data):
    return hashlib.sha256(json.dumps(data, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def clean(text):
    # Only pass the actual messages. Redact common simulated credential fields in traces.
    text = re.sub(r"(?i)\bBearer\s+[a-z0-9_.~+/-]+", "Bearer [redacted]", text)
    text = re.sub(
        r"""(?i)(["']?(?:password|refresh_token|access_token|api_key|secret|token)["']?\s*[:=]\s*["'])([^"'\n]+)(["'])""",
        r"\1[redacted]\3",
        text,
    )
    if re.search(r"sk-[A-Za-z0-9_-]{20,}|-----BEGIN [A-Z ]*PRIVATE KEY-----", text):
        raise ValueError("Possible credential in training trace. Inspect it locally.")
    return text


def collect(base, bench, arm, role, ids, cfg):
    data, stats = [], Counter()
    rule = None
    for task in ids:
        directory = base / bench / "train" / arm / task
        result = directory / "result.json"
        if not result.is_file():
            stats["missing"] += 1
            continue
        r = read(result)
        p = r["params"]
        if (p["split"], p["id"], p["arm"], p["bench"], p["smoke"], p["model"], p["student"]) != (
            "train",
            task,
            arm,
            bench,
            False,
            cfg["model"],
            None,
        ):
            raise ValueError("Unexpected provenance: " + str(result))
        if rule is None:
            rule = p["guides"]
        if rule != p["guides"]:
            raise ValueError("Different guidelines in the same arm")
        if not r["success"]:
            stats["unsuccessful"] += 1
            continue
        if not (directory / "trace.jsonl").is_file():
            raise ValueError("No trace for " + task)
        n = 0
        for item in rows(directory / "trace.jsonl"):
            if item["role"] != role:
                continue
            msgs = [dict(role=m["role"], content=clean(m["content"])) for m in item["messages"]]
            msgs.append(dict(role="assistant", content=clean(item["answer"])))
            data.append(dict(task_id=task, messages=msgs))
            n += 1
        stats["usable_tasks" if n else "no_matching_turns"] += 1
    stats["examples"] = len(data)
    return data, dict(stats)


def package(run, bench, arm, role, n, action):
    tr = split(bench, "train")
    test = split(bench, "test")
    if set(tr) & set(test):
        raise ValueError("train/test overlap")
    base = ROOT / "suite-runs" / run
    ids = sample_ids(tr, n)
    print("Selected", len(ids), "of", len(tr), "training tasks.", bench, arm, role)
    if not (base / "run.json").is_file():
        print("No suite run yet. Start Run-ACON.ps1 -Mode Live -Stage Collect first.")
        if action == "pack":
            raise SystemExit(2)
        return
    cfg = read(base / "run.json")
    if cfg["revision"] != REVISION:
        raise ValueError("Source revision mismatch")
    records, info = collect(base, bench, arm, role, ids, cfg)
    print("Counts", info)
    if action == "status":
        return
    if info.get("missing"):
        raise SystemExit("Collection incomplete. Resume Collect with the same RunId and TrainCount.")
    if info.get("usable_tasks", 0) < 2:
        raise SystemExit(
            "Need >=2 successful tasks with matching turns. Increase TrainCount or inspect traces."
        )
    meta = dict(
        benchmark=bench,
        arm=arm,
        role=role,
        teacher=cfg["model"],
        revision=REVISION,
        split="train",
        counts=info,
    )
    body = dict(meta=meta, records=records)
    key = digest(body)
    dest = ROOT / "kaggle-transfer" / run / "upload" / ("acon_" + key[:16] + ".json")
    save(dest, dict(**body, sha256=key))
    print("Review this ONE file before private transfer:", dest)


def results(base):
    found = {p.stem[5:]: p for p in (base / "upload").glob("acon_*.json")}
    found.update({p.stem[5:]: p for p in (base / "private-job/data").glob("acon_*.json")})
    found.update({p.stem[5:]: p for p in (base / "batch5/data").glob("acon_*.json")})
    data = []
    for path in sorted((base / "return").rglob("acon_metrics*.json")):
        r = read(path)
        key = r["data_sha256"]
        if key[:16] not in found:
            raise ValueError("No matching local training file for " + str(path))
        original = read(found[key[:16]])
        if key != digest({"meta": original["meta"], "records": original["records"]}):
            raise ValueError("Data fingerprint mismatch")
        meta = original["meta"]
        if r["meta"] != meta:
            raise ValueError("Wrong metadata")
        data.append(
            dict(
                bench=meta["benchmark"],
                arm=meta["arm"],
                role=meta["role"],
                student=r["model"],
                trial=r["trial"],
                max_len=r["max_len"],
                train_n=r["train_n"],
                valid_n=r["valid_n"],
                loss_before=r["loss_before"],
                loss_after=r["loss_after"],
                peak_GiB=r["peak_GiB"],
                train_seconds=r["train_seconds"],
                truncated=r["truncated"],
                skipped=r["skipped"],
                data_sha256=key,
            )
        )
    if not data:
        raise SystemExit("Place acon_metrics.json under " + str(base / "return"))
    output = base / "kaggle_scores.csv"
    with output.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=data[0].keys())
        w.writeheader()
        w.writerows(data)
    print("Verified", len(data), "metrics files.", output)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["pack", "status", "results"])
    p.add_argument("--run-id", default="pro2")
    p.add_argument("--bench", choices=list(BENCH), default="appworld")
    p.add_argument("--arm", choices="h-prompt h-ut h-co o-prompt o-ut o-co".split(), default="h-prompt")
    p.add_argument("--role", choices=["compressor", "agent"], default="compressor")
    p.add_argument("--train-count", type=int, default=10)
    a = p.parse_args()
    if (
        not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,62}", a.run_id)
        or a.run_id.endswith(".")
        or not 0 <= a.train_count <= 100
    ):
        p.error("Invalid RunId or TrainCount")
    if a.action == "results":
        results(ROOT / "kaggle-transfer" / a.run_id)
    else:
        package(a.run_id, a.bench, a.arm, a.role, a.train_count, a.action)
