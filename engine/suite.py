"""PowerShell entrypoint for resumable ACON experiments."""

import argparse
from collections import defaultdict, Counter
from statistics import mean
import csv
import logging
import re
from suite_config import (
    MAIN,
    ABLATE,
    ROOT,
    REVISION,
    BENCH,
    MODEL,
    STUDENTS,
    THRESHOLDS,
    read,
    rows,
    save,
    split,
    verify,
)
from suite_runtime import Gateway, PilotStopped, trajectory, local, get_weights
from suite_opt import Optimizer


def report(base):
    groups = defaultdict(list)
    for p in base.glob("*/test/*/*/result.json"):
        r = read(p)
        groups[(r["params"]["bench"], p.parent.parent.name)].append(r)
    results = []
    for (b, arm), rs in sorted(groups.items()):
        entry = dict(
            dataset=b,
            arm=arm,
            n=len(rs),
            expected=(read(base/"plan-b.json").get("risk_n",30) if (base/"plan-b.json").exists() else 30) if arm=="rba-pilot" else {"appworld": 168, "officebench": 95, "8qa": 100}[b],
        )
        for key in (
            "score",
            "f1",
            "steps",
            "peak",
            "dependency",
            "compressions",
            "elapsed",
        ):
            if key in rs[0]:
                entry[key] = round(mean(x[key] for x in rs), 5)
        entry.update(
            peak_k=round(entry["peak"] / 1000, 4),
            dep_m=round(entry["dependency"] / 1e6, 4),
        )
        results.append(entry)
    usage = defaultdict(Counter)
    for f in base.rglob("requests.jsonl"):
        for x in rows(f):
            u = x["usage"]
            usage[x["role"]].update(
                calls=1,
                input=u["input_tokens"],
                output=u["output_tokens"],
                cached=(u.get("input_tokens_details") or {}).get("cached_tokens", 0),
            )
    pending = [read(p) for p in base.glob("*/test/*/*/deferred.json")
               if not (p.parent / "result.json").exists()]
    if pending:
        print("Pending test trajectories without scores:", len(pending), flush=True)
    save(
        base / "summary.json",
        dict(
            test=results,
            pending=pending,
            usage=usage,
            attempts=sum(1 for _ in rows(base / "attempts.jsonl")),
        ),
    )
    with (base / "scores.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames="dataset arm n expected score f1 steps peak dependency peak_k dep_m compressions elapsed".split(),
        )
        writer.writeheader()
        writer.writerows(results)
    print("Saved", base / "summary.json")


def select_arms(a, b):
    if a.stage=="riskablate":
        from risk_ablation import ARMS
        return list(ARMS) if b=="appworld" else []
    if a.stage in ("riskpilot","riskfull"):
        from plan_b import THRESHOLD_ARMS,CORE
        return MAIN+THRESHOLD_ARMS+["ba-fixed","rba-pilot"] if b=="appworld" else CORE
    if a.stage=="planb":
        from plan_b import arms
        return arms(b)
    if a.stage == "collect":
        return []
    if a.stage == "compare":
        return ["full", a.arm]
    if a.stage == "pilot":
        return ["full", "h-prompt"]
    if a.stage == "baselines":
        return [m for m in MAIN if not m.endswith(("-ut", "-co"))]
    if a.stage in ("fit", "export", "train"):
        return []
    if a.stage == "student":
        return ["h-ut", "o-ut"]
    if a.stage == "alt":
        return ["h-alt-" + a.alternative] if b == "appworld" else []
    if a.stage == "ablate":
        return ABLATE if b == "appworld" else []
    if a.stage == "all" and b == "appworld":
        return MAIN + ABLATE
    return MAIN


def qa_check():
    import httpx

    try:
        r = httpx.post(
            "http://127.0.0.1:8005/retrieve",
            timeout=30,
            trust_env=False,
            json=dict(queries=["Albert Einstein"], topk=3, return_scores=True),
        )
        r.raise_for_status()
        assert r.json()["result"][0][0]["document"]["contents"]
    except Exception as e:
        raise PilotStopped(
            "Start -Mode WikiServer in a separate terminal before using 8qa."
        ) from e


def ensure_retriever():
    try:
        qa_check()
        return
    except PilotStopped:
        pass
    from wiki_server import Retriever
    from suite_runtime import attach_retriever

    if not (ROOT / ".wiki/offsets.bin").is_file():
        raise PilotStopped("8QA corpus missing. Run -Mode WikiSetup before inference.")
    engine = Retriever()
    import atexit

    atexit.register(engine.close)
    if not engine.search("Albert Einstein", 3):
        raise PilotStopped("8QA local search failed.")
    attach_retriever(engine)
    print("In-process wiki-18 BM25 search is ready.")


def preflight(a, benches):
    if "8qa" in benches:
        ensure_retriever()
    if "officebench" in benches:
        from experiments.officebench.utils import evaluate  # noqa: F401  (preflight)
        from productive_agents.agents.officebench import OfficeBenchAgent  # noqa: F401  (preflight)
    if "appworld" in benches:
        from appworld import AppWorld  # noqa: F401  (preflight)
    for b in benches:
        arms = select_arms(a, b)
        if "retrieval" in arms:
            local("retrieval")
        if "h-lingua" in arms:
            local("lingua")


def work(g, b, items):
    from suite_dual import batch

    a = g.args
    if a.stage=="riskablate":
        from risk_ablation import schedule
        return schedule(g,items)
    if a.stage in ("riskpilot","riskfull") and b=="appworld":
        from risk_v2 import schedule
        return schedule(g,items)
    if a.stage=="planb" and b=="appworld":
        from plan_b import execute
        return execute(g,items)
    arms = select_arms(a, b)
    opt = Optimizer(g, b)
    if a.stage == "collect":
        from kaggle_pack import sample_ids

        train = split(b, "train")
        guides = opt.guides(a.arm)
        batch(
            g,
            (
                (b, "train", train[tid], a.arm, a.arm, guides)
                for tid in sample_ids(train, a.train_count)
            ),
        )
        return
    if a.stage == "fit":
        for side in "ho":
            opt.run(side, "co")
        return
    if a.stage == "student":
        from suite_student import evaluate_student

        evaluate_student(g, b, items)
        return
    if a.stage == "pilot" and b == "appworld":
        from run_pilot import choose_tasks
        from appworld import load_task_ids

        items = {
            x["task_id"]: items[x["task_id"]] for x in choose_tasks(load_task_ids)[0]
        }
    if a.limit:
        items = dict(list(items.items())[: a.limit])
    if a.stage == "pilot":
        items = dict(list(items.items())[:10])
    for arm in arms:
        guide = opt.guides(arm)
        batch(g, ((b, "test", item, arm, arm, guide) for item in items.values()))
    if a.stage in ("export", "all"):
        for side in "ho":
            opt.export(side)
            if b == "appworld":
                opt.export(side, plain=True)


def main():
    logging.disable(logging.INFO)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--mode",
        choices="plan check smoke weights live summary train".split(),
        default="plan",
    )
    p.add_argument(
        "--stage",
        choices="pilot baselines fit main ablate alt export student all collect compare planb riskpilot riskfull riskablate".split(),
        default="pilot",
    )
    p.add_argument(
        "--arm",
        choices="h-prompt h-ut h-co o-prompt o-ut o-co".split(),
        default="h-prompt",
    )
    p.add_argument("--train-count", type=int, default=10)
    p.add_argument("--bench", choices=["all", *BENCH], default="all")
    p.add_argument("--model", default=MODEL)
    p.add_argument("--optimizer", default=MODEL)
    p.add_argument("--alternative", default="o3")
    p.add_argument("--student", choices=[*STUDENTS, "all"], default="q8")
    p.add_argument("--role", choices=["agent", "compressor", "both"], default="both")
    p.add_argument("--profile", default="pro2")
    p.add_argument("--run-id", default="pro2")
    p.add_argument("--max-calls", type=int, default=400)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--cost-weight", type=float, default=0.1)
    p.add_argument("--candidates", type=int, default=5)
    p.add_argument("--spend-plan", action="store_true")
    p.add_argument("--workers", type=int, choices=(1, 2), default=1)
    a = p.parse_args()
    if a.stage=="riskablate" and (a.bench!="appworld" or a.limit or a.run_id!="pro2" or a.mode not in ("plan","live")):
        p.error("RiskAblate requires full AppWorld pro2 plan or live")
    if a.stage in ("planb","riskpilot","riskfull") and (a.limit or a.bench!="all"):
        p.error("PlanB uses full splits and all three benchmarks")
    if a.workers == 2 and a.stage == "student":
        p.error("Student requires one worker")
    if a.stage == "collect" and (a.limit or not 0 <= a.train_count <= 100):
        p.error(
            "Collect uses -TrainCount, not -Limit. 0 collects the full train split."
        )
    for x in (a.profile, a.run_id, a.model, a.optimizer, a.alternative):
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,62}", x) or x.endswith("."):
            p.error("Invalid profile, run ID or model")
    if (
        a.max_calls < 1
        or a.limit < 0
        or not 1 <= a.candidates <= 10
        or not 0 <= a.cost_weight <= 1
    ):
        p.error("Invalid limits")
    if (
        a.mode == "live"
        and not a.spend_plan
        and not (a.stage == "student" and a.role == "agent")
    ):
        p.error("Live inference requires -SpendPlan")
    if a.profile.lower() in ("pilot", "default"):
        p.error("Select a separate profile")
    if a.mode == "weights":
        return get_weights()
    benches = list(BENCH) if a.bench == "all" else [a.bench]
    if a.stage in ("alt", "ablate") and a.mode in ("live", "plan"):
        if "appworld" not in benches:
            p.error("AppWorld-only ablation")
        benches = ["appworld"]
    if a.stage == "alt" and a.alternative == a.optimizer:
        p.error("Select a distinct optimizer")
    base = ROOT / ("suite-smoke" if a.mode == "smoke" else "suite-runs") / a.run_id
    if a.mode == "summary":
        if not base.is_dir():
            p.error("Unknown run")
        return report(base)
    if a.mode == "train":
        from suite_student import train

        return train(base, benches, a)
    g = Gateway(a, base)
    if a.mode == "check":
        names = {a.model, a.optimizer}
        if a.stage == "alt":
            names.add(a.alternative)
        g.login(names)
        print("No inference requests made.")
        return
    print("Verified source files:", verify(), flush=True)
    tasks = {}
    for b in benches:
        train_ids = set(split(b, "train"))
        if a.stage == "collect":
            print(
                b,
                a.arm,
                "training target",
                min(a.train_count or len(train_ids), len(train_ids)),
            )
        if a.stage in ("collect", "compare") and not a.arm.endswith("-prompt"):
            print(
                "Learning UT/CO may additionally run the ENTIRE training split and candidate rollouts."
            )
        tasks[b] = split(b, "test")
        if train_ids.intersection(tasks[b]):
            raise ValueError("Train/test leakage")
        arms = select_arms(a, b)
        n = min(
            len(tasks[b]),
            a.limit or len(tasks[b]),
            10 if a.stage == "pilot" else len(tasks[b]),
        )
        if a.mode != "smoke":
            print(
                b,
                len(train_ids),
                "train",
                len(tasks[b]),
                "test",
                len(arms) * n - (138 if "rba-pilot" in arms and a.stage=="riskpilot" else 0),
                "target test trajectories (excluding student)",
                arms,
            )
    if a.mode == "plan":
        print("Training, selection and export are additional. No login or model call.")
        return
    if a.mode == "smoke":
        for b in benches:
            for arm in ("full", "h-prompt", "o-prompt", "both-ut"):
                guide = (
                    {"h": "offline fixture", "o": "offline fixture"}
                    if arm == "both-ut"
                    else {}
                )
                r = trajectory(
                    g, b, "test", next(iter(tasks[b].values())), arm, arm, guide
                )
                if arm != "full" and not r["compressions"]:
                    raise AssertionError(f"No {arm} compression on {b}")
        print(
            "OFFLINE ONLY: fixture actions, no model requests and no valid research scores."
        )
        return
    preflight(a, benches)
    base.mkdir(parents=True, exist_ok=True)
    from filelock import FileLock

    with FileLock(str(ROOT / ".suite.lock"), timeout=0):
        meta = base / "run.json"
        settings = dict(
            profile=a.profile,
            model=a.model,
            optimizer=a.optimizer,
            candidates=a.candidates,
            cost_weight=a.cost_weight,
            revision=REVISION,
            thresholds={k: list(v) for k, v in THRESHOLDS.items()},
            retrieval="all-MiniLM-L6-v2",
            reasoning="low",
            version=1,
        )
        if meta.exists() and read(meta) != settings:
            p.error("Run settings differ. Choose a new run ID.")
        if a.stage == "student":
            from suite_student import require_adapters

            require_adapters(base, benches, a)
        if a.stage != "student" or a.role != "agent":
            models = {a.model}
            if a.stage not in ("pilot", "baselines", "student"):
                models.add(a.optimizer)
            if a.stage == "alt":
                models.add(a.alternative)
            g.login(models)
        save(meta, settings)
        if a.stage in ("riskpilot","riskfull"):
            save(base/"plan-b.json",dict(test=3636 if a.stage=="riskfull" else 3498,exploration=90,pilot=30,risk_n=168 if a.stage=="riskfull" else 30,arms={b:select_arms(a,b) for b in benches}))
        if a.stage=="planb":
            save(base/"plan-b.json",dict(test=3804,exploration=90,arms={b:select_arms(a,b) for b in benches}))
        if a.workers == 2:
            from suite_dual import Dual

            g.dual = Dual(g)
        try:
            for index, b in enumerate(benches):
                if index and a.workers == 2:
                    # Fresh interpreters per benchmark. Keep the authenticated parent and call counter.
                    g.dual.close()
                    g.dual = None
                    g.abort.clear()
                    g.dual = Dual(g)
                work(g, b, tasks[b])
                import os
                if a.stage=='planb' and b=='appworld' and os.environ.get('ACON_PREPARE_ONLY')=='1':
                    break
        except BaseException as err:
            from datetime import datetime

            with (base / "stops.jsonl").open("a", encoding="utf8") as log:
                import json

                log.write(
                    json.dumps(
                        dict(
                            time=datetime.now().isoformat(),
                            calls=g.calls,
                            error=type(err).__name__,
                            reason=str(err)[:240]
                            if isinstance(err, PilotStopped)
                            else "",
                            cause=type(err.__cause__).__name__,
                        )
                    )
                    + "\n"
                )
            raise
        finally:
            if g.dual:
                g.dual.close()
            report(base)


if __name__ == "__main__":
    main()
