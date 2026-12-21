"""Deterministic ACON mechanism replication and budgeted agent harness experiments."""
import argparse
import csv
import json
import platform
import random
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
SEED = 20261211
LAMBDA = 0.022
LABELS = ("ticket_id", "version", "amount", "currency", "approval", "digest",
          "timestamp", "status")
BASE = frozenset(("ticket_id", "status", "timestamp"))
METHODS = ("Fixed", "Success only", "No budget input", "No bookmark", "Adaptive")
BUDGETS = (12, 20, 30)


def csv_write(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def table_check(out):
    rows = []
    with (ROOT / "data" / "paper_tables.csv").open(encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            peak0 = float(row["full_peak_k"])
            peak1 = float(row["acon_peak_k"])
            rows.append(dict(row, peak_reduction_pct=round(100 * (1 - peak1 / peak0), 2),
                             score_delta=round(float(row["acon_score"]) -
                                               float(row["full_score"]), 4)))
    csv_write(out / "paper_recalculated.csv", rows)


def gen_history(seed, count):
    rng = random.Random(seed)
    result = []
    for i in range(count):
        observations = []
        expected = {}
        for key in LABELS:
            value = "%06x" % rng.randrange(16 ** 6)
            noise = " ".join("log%03d" % rng.randrange(300) for _ in range(rng.randint(7, 24)))
            observations.append((key, value, noise))
            expected[key] = value
        rng.shuffle(observations)
        keyset = rng.sample(LABELS, k=rng.randint(2, 4))
        keyset = [key for key in keyset if key != "timestamp"]
        if not keyset:
            keyset = ["ticket_id"]
        # The final request appears after the tool trace has been compacted.
        result.append((i, observations, {key: expected[key] for key in keyset}))
    return result


def history_run(task, mode, keep=frozenset()):
    task_id, observations, expected = task
    recent = []
    compressed = {}
    peak = 0
    total = 0
    for key, value, noise in observations:
        recent.append((key, value, noise))
        if mode != "Full" and len(recent) > 2:
            old_key, old_value, _ = recent.pop(0)
            if old_key in keep:
                compressed[old_key] = old_value
        size = sum(2 + len(raw.split()) for _, _, raw in recent) + 2 * len(compressed)
        peak = max(peak, size)
        total += size
    visible = dict(compressed)
    visible.update((key, value) for key, value, _ in recent)
    matched = sorted(key for key, value in expected.items() if visible.get(key) == value)
    missed = sorted(set(expected) - set(matched))
    return dict(task=task_id, success=int(not missed), peak=peak, total=total,
                matched=matched, missing=missed)


def fit_retention(train):
    keep = BASE
    additions = []
    # Same-task contrast: full history succeeds, the current compressed run can fail.
    for _ in range(4):
        failures = Counter()
        for task in train:
            full = history_run(task, "Full")
            partial = history_run(task, "UT", keep)
            if full["success"] and not partial["success"]:
                failures.update(partial["missing"])
        candidates = set(failures) - set(keep)
        if not candidates:
            break
        key = min(candidates, key=lambda item: (-failures[item], item))
        keep |= {key}
        additions.append((key, failures[key]))
    # Compression pass uses reads from successful compressed runs.
    used = set()
    for task in train:
        run = history_run(task, "UT", keep)
        if run["success"]:
            used.update(run["matched"])
    return keep, keep & used, additions


def replicate(out):
    keep, trimmed, additions = fit_retention(gen_history(SEED + 1, 400))
    test = gen_history(SEED + 2, 500)
    records, rows = [], []
    for mode, fields in (("Full", frozenset()), ("FIFO", frozenset()), ("Generic", BASE),
                         ("UT", keep), ("UT+CO", trimmed)):
        runs = [dict(method=mode, **history_run(task, mode, fields)) for task in test]
        records.extend(runs)
        rows.append(dict(method=mode, n=len(runs), success=mean(r["success"] for r in runs),
                         peak=mean(r["peak"] for r in runs), total=mean(r["total"] for r in runs)))
    csv_write(out / "compression_summary.csv", rows)
    (out / "compression_traces.jsonl").write_text(
        "".join(json.dumps(r, sort_keys=True) + "\n" for r in records), encoding="utf-8")
    (out / "retention_rules.json").write_text(json.dumps(
        dict(initial=sorted(BASE), additions=additions, utility=sorted(keep),
             compact=sorted(trimmed), removed=sorted(keep - trimmed)), indent=2), encoding="utf-8")


# State = (evidence quality, bookmark presence, restore price, service class).
# Quality 0/1/2 means absent/weak/exact.  Ordered task steps require exact verification.
EXACT = 2
COST_RETRY = 4
COST_SUBMIT = 1


def gen_workflows(seed, count, shifted=False):
    rng = random.Random(seed)
    workflows = []
    for _ in range(count):
        records = []
        for _ in range(rng.randint(4, 7)):
            quality = rng.choices((0, 1, 2), (0.51, 0.38, 0.11) if shifted
                                  else (0.23, 0.50, 0.27))[0]
            available = int(rng.random() < (0.65 if shifted else 0.83))
            price = rng.choices((2, 5), (0.24, 0.76) if shifted else (0.69, 0.31))[0]
            profile = int(rng.random() < (0.33 if shifted else 0.57))
            # Opaque originals and exact lookup pointer. Random tapes are paired across policies.
            raw = "%016x" % rng.getrandbits(64)
            guesses = tuple(rng.random() for _ in range(32))
            fetches = tuple(rng.random() for _ in range(8))
            records.append(((quality, available, price, profile), raw, guesses, fetches))
        workflows.append(records)
    return workflows


def guess_prob(quality, profile):
    return ((0.025, 0.09), (0.33, 0.67), (1.0, 1.0))[quality][profile]


def retry_prob(profile, shifted):
    return ((0.17, 0.59) if shifted else (0.31, 0.78))[profile]


def fits(train):
    counts = Counter()
    submit, retry = defaultdict(list), defaultdict(list)
    for task in train:
        for state, _, guesses, fetches in task:
            quality, _, _, profile = state
            counts[state] += 1
            submit[quality, profile].append(int(guesses[0] < guess_prob(quality, profile)))
            retry[profile].append(int(fetches[0] < retry_prob(profile, False)))
    count = sum(counts.values())
    return (tuple((state, n / count) for state, n in sorted(counts.items())),
            {key: (sum(values) + 1) / (len(values) + 2) for key, values in submit.items()},
            {key: (sum(values) + 1) / (len(values) + 2) for key, values in retry.items()})


def legal(state, budget):
    quality, available, price, _ = state
    actions = {"stop": 0}
    if budget >= COST_SUBMIT:
        actions["submit"] = COST_SUBMIT
    if quality != EXACT and available and budget >= price:
        actions["restore"] = price
    if quality != EXACT and budget >= COST_RETRY:
        actions["retry"] = COST_RETRY
    return actions


def fixed_policy(state, budget, remaining, actions):
    quality, _, price, profile = state
    if quality == EXACT:
        return "submit" if "submit" in actions else "stop"
    # Reserve one verification unit per remaining checkpoint.
    spare = budget - remaining
    if "restore" in actions and price <= spare and (quality == 0 or price == 2):
        return "restore"
    if "retry" in actions and spare >= COST_RETRY and quality == 0 and profile:
        return "retry"
    if "restore" in actions and price <= spare:
        return "restore"
    return "submit" if "submit" in actions else "stop"


def learned_policy(model, penalty=LAMBDA, use_budget=True, use_archive=True):
    distribution, submit_fit, retry_fit = model
    if not use_archive:
        collapsed = Counter()
        for (quality, _, price, profile), weight in distribution:
            collapsed[quality, 0, price, profile] += weight
        distribution = tuple(sorted(collapsed.items()))

    @lru_cache(None)
    def next_value(budget, remaining):
        if not remaining:
            return 1.0
        if budget < remaining:
            return 0.0
        return sum(weight * value(state, budget, remaining) for state, weight in distribution)

    def scores(state, budget, remaining, actions):
        quality, available, price, profile = state
        exact = (EXACT, available, price, profile)
        output = {"stop": 0.0}
        if "submit" in actions:
            p = 1.0 if quality == EXACT else submit_fit[quality, profile]
            after = budget - COST_SUBMIT
            output["submit"] = (p * next_value(after, remaining - 1) +
                                (1 - p) * value(state, after, remaining) -
                                penalty * COST_SUBMIT)
        if "restore" in actions:
            output["restore"] = value(exact, budget - price, remaining) - penalty * price
        if "retry" in actions:
            p = retry_fit[profile]
            after = budget - COST_RETRY
            output["retry"] = (p * value(exact, after, remaining) +
                               (1 - p) * value(state, after, remaining) -
                               penalty * COST_RETRY)
        return output

    @lru_cache(None)
    def value(state, budget, remaining):
        if budget < remaining:
            return 0.0
        return max(scores(state, budget, remaining, legal(state, budget)).values())

    def policy(state, budget, remaining, actions):
        # Same legal mask, but open-loop reference budget in the ablation's value scores.
        rating_budget = budget if use_budget else 5 * remaining
        available_actions = {
            action: price for action, price in actions.items() if price <= rating_budget
        }
        rating = scores(state, rating_budget, remaining, available_actions)
        return max(rating, key=rating.get)

    return policy


def run_workflow(records, budget, policy, shifted, use_archive=True, trace=None):
    limit = budget
    archive = {index: r[1] for index, r in enumerate(records) if r[0][1] and use_archive}
    steps = Counter()
    completed = 0
    for index, (base, original, guesses, fetches) in enumerate(records):
        quality, _, price, profile = base
        seen = original if quality == EXACT else None
        state = quality, int(index in archive), price, profile
        submit_index = retry_index = 0
        while True:
            actions = legal(state, budget)
            action = policy(state, budget, len(records) - index, actions)
            cost = actions[action]
            if trace is not None:
                trace.append(dict(checkpoint=index, quality=state[0], bookmark=state[1],
                                  before=budget, action=action, cost=cost))
            steps[action] += 1
            budget -= cost
            if action == "stop":
                break
            if action == "restore":
                seen = archive[index]
            if action == "retry":
                if fetches[retry_index] < retry_prob(profile, shifted):
                    seen = original
                retry_index += 1
            if action == "submit":
                # Weak/absent answers can accidentally match via the stochastic proxy.
                quality = state[0]
                correct = (seen == original or
                           guesses[submit_index] < guess_prob(quality, profile))
                submit_index += 1
                if correct:
                    completed += 1
                    break
            if seen is not None:
                state = (EXACT, state[1], price, profile)
        if action == "stop":
            break
    assert 0 <= budget <= limit
    return dict(success=int(completed == len(records)), cost=limit - budget,
                restores=steps["restore"], retries=steps["retry"], submits=steps["submit"],
                early_stop=steps["stop"], completed=completed)


def paired_ci(pairs, seed):
    # Nonparametric paired bootstrap of task-level success difference.
    rng = random.Random(seed)
    delta = [a - b for a, b in pairs]
    n = len(delta)
    sample = sorted(sum(delta[rng.randrange(n)] for _ in range(n)) / n for _ in range(1500))
    return mean(delta), sample[37], sample[1462]


def controller(out):
    model = fits(gen_workflows(SEED + 11, 3200))
    policies = dict(zip(METHODS, (fixed_policy, learned_policy(model, 0),
                                 learned_policy(model, use_budget=False),
                                 learned_policy(model, use_archive=False),
                                 learned_policy(model))))
    summaries, raw, comparisons, example = [], [], [], None
    for split, seed, shifted in (("test", SEED + 12, False), ("shift", SEED + 13, True)):
        cases = gen_workflows(seed, 600, shifted)
        for budget in BUDGETS:
            runs = {}
            for method, policy in policies.items():
                observations = [run_workflow(case, budget, policy, shifted,
                                             use_archive=(method != "No bookmark"))
                                for case in cases]
                runs[method] = observations
                raw.extend(dict(split=split, budget=budget, method=method, task=i, **r)
                           for i, r in enumerate(observations))
                summaries.append(dict(split=split, budget=budget, method=method, n=len(cases),
                                      **{key: mean(r[key] for r in observations)
                                         for key in observations[0]}))
            for method in METHODS[:-1]:
                pairs = [(a["success"], b["success"]) for a, b in zip(runs["Adaptive"], runs[method])]
                difference, low, high = paired_ci(pairs, seed + budget)
                comparisons.append(dict(split=split, budget=budget, reference=method,
                                        delta=difference, low=low, high=high))
            if split == "test" and budget == 20:
                for i, (a, b) in enumerate(zip(runs["Adaptive"], runs["Fixed"])):
                    if a["success"] and not b["success"]:
                        trace_a, trace_b = [], []
                        run_workflow(cases[i], budget, policies["Adaptive"], False, trace=trace_a)
                        run_workflow(cases[i], budget, fixed_policy, False, trace=trace_b)
                        example = dict(task=i, budget=budget, adaptive=trace_a, fixed=trace_b)
                        break
    csv_write(out / "harness_summary.csv", summaries)
    csv_write(out / "harness_tasks.csv", raw)
    csv_write(out / "harness_paired_bootstrap.csv", comparisons)
    (out / "example_trace.json").write_text(json.dumps(example, indent=2), encoding="utf-8")
    (out / "controller_model.json").write_text(json.dumps(dict(
        state_distribution=list(model[0]), submit_probability=[
            [key, prob] for key, prob in sorted(model[1].items())],
        retry_probability=model[2]), indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    table_check(args.out)
    replicate(args.out)
    controller(args.out)
    (args.out / "run_config.json").write_text(json.dumps(dict(
        python=platform.python_version(), seed=SEED, cost_penalty=LAMBDA,
        budgets=BUDGETS, compression_train=400, compression_test=500,
        harness_train=3200, harness_test_per_split=600, bootstrap_replicates=1500),
        indent=2), encoding="utf-8")
    print("Results written to", args.out)


if __name__ == "__main__":
    main()
