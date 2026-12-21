"""Check per-task coverage, budget constraints, and aggregate consistency."""
import argparse
import csv
import json
from collections import defaultdict
from math import isclose
from pathlib import Path
from statistics import mean

from experiment import BUDGETS, METHODS, ROOT


def read(directory, name):
    with (directory / name).open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    path = args.results
    groups = defaultdict(dict)
    for row in read(path, "harness_tasks.csv"):
        key = (row["split"], int(row["budget"]), row["method"])
        task = int(row["task"])
        assert task not in groups[key]
        assert 0 <= int(row["cost"]) <= key[1]
        assert int(row["success"]) + int(row["early_stop"]) == 1
        if row["method"] == "No bookmark":
            assert int(row["restores"]) == 0
        groups[key][task] = row
    keys = {(split, budget, method) for split in ("test", "shift")
            for budget in BUDGETS for method in METHODS}
    assert set(groups) == keys
    summaries = read(path, "harness_summary.csv")
    assert len(summaries) == len(keys)
    for row in summaries:
        group = groups[row["split"], int(row["budget"]), row["method"]]
        assert set(group) == set(range(600))
        for column in ("success", "cost", "restores", "retries", "submits", "early_stop", "completed"):
            assert isclose(float(row[column]), mean(int(r[column]) for r in group.values()))
    for row in read(path, "harness_paired_bootstrap.csv"):
        key = (row["split"], int(row["budget"]))
        adaptive = groups[(*key, "Adaptive")]
        baseline = groups[(*key, row["reference"])]
        delta = mean(int(adaptive[i]["success"]) - int(baseline[i]["success"]) for i in adaptive)
        assert isclose(float(row["delta"]), delta)
        assert -1 <= float(row["low"]) <= float(row["high"]) <= 1
    compression = defaultdict(list)
    for line in (path / "compression_traces.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        assert row["success"] == int(not row["missing"])
        compression[row["method"]].append(row)
    for row in read(path, "compression_summary.csv"):
        runs = compression[row["method"]]
        assert {r["task"] for r in runs} == set(range(500))
        assert len(runs) == int(row["n"]) == 500
        for metric in ("success", "peak", "total"):
            assert isclose(float(row[metric]), mean(r[metric] for r in runs))
    print("Verified 18,000 controller runs and 2,500 compression runs.")


if __name__ == "__main__":
    main()
