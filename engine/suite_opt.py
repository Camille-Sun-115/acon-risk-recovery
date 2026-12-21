"""One UT -> CO round. Only training trajectories can enter either optimizer."""

from statistics import mean
from jinja2 import Template
from suite_runtime import PilotStopped, trajectory
from responses_adapter import TaskRejection, REJECTIONS
from suite_config import read, save, rows, template, EXP


def crop(s, n):
    return s if len(s) <= n else s[: n // 2] + "\n...[clipped]...\n" + s[-n // 2 :]


def evidence(path, role=None):
    # Preserve decisions and most recent tool output, avoid duplicating all prefixes.
    seq = []
    for x in rows(path / "trace.jsonl"):
        if role and x["role"] != role:
            continue
        seq.append(
            x["role"]
            + "\n"
            + crop(x["messages"][-1]["content"], 1600)
            + "\n"
            + crop(x["answer"], 1200)
        )
    return crop("\n".join(seq), 40000)


def critique(side, stage, task, full, compressed):
    prefix = "history" if side == "h" else "observation"
    name = prefix + (
        "_context_reducer_analysis_prompt" if stage == "co" else "_regression_prompt"
    )
    prompt = Template(
        (EXP / "prompt_optimizer/prompts" / (name + ".jinja")).read_text(
            encoding="utf8"
        )
    )
    brief = evidence(compressed)
    summaries = evidence(compressed, "compressor")
    if stage == "solo":
        return (
            "Diagnose information lost in this failed history-compressed trajectory. Give specific transferable "
            "retention rules based only on this failure. Do not solve the task.\n"
            + brief
        )
    return prompt.render(
        task_name=task,
        baseline_success=True,
        optimized_success=False,
        baseline_history=evidence(full) if stage == "ut" else "",
        optimized_history=brief if stage == "ut" else summaries,
        failure_report="See trajectory.",
        optimization_history_txt=summaries,
        orig_chars=len(summaries),
        next_session=brief,
        next_context=brief,
        obs_pair_text=summaries,
    )


def select(candidates, results, weight):
    costs = [mean(x["cost"] for x in batch) for batch in results]
    denom = max(1, max(costs))
    table = []
    for rule, batch, cost in zip(candidates, results, costs):
        reward = mean(float(x["success"]) for x in batch)
        table.append(
            dict(
                rule=rule,
                success=reward,
                mean_input=cost,
                objective=reward - weight * cost / denom,
            )
        )
    return max(table, key=lambda x: x["objective"])["rule"], table


def common_training(g, jobs, out, phase):
    """Drop explicit service rejections across a whole comparison, never missing files."""
    ids = list(dict.fromkeys(t["id"] for _,_,t,*_ in jobs))
    def exclusions():
        excluded = {}
        for b,k,t,arm,folder,rule in jobs:
            path = g.base/b/k/folder/t["id"]
            if (path/"deferred.json").exists() and not (path/"result.json").exists():
                reason = read(path/"deferred.json")["reason"]
                if reason not in REJECTIONS:
                    raise PilotStopped("Unrecognized training exclusion")
                excluded.setdefault(t["id"],{})[folder] = reason
        keep = [i for i in ids if i not in excluded]
        save(out/(phase+".json"),dict(considered_ids=ids,excluded=excluded,retained_ids=keep))
        return keep
    allowed = set(exclusions())
    pending = [job for job in jobs if job[2]["id"] in allowed]
    if g.dual:
        g.dual.run(pending,paired_train=True)
    else:
        for job in pending:
            b,k,t,arm,folder,rule = job
            if t["id"] not in allowed:
                continue
            try:
                trajectory(g,*job)
            except TaskRejection as exc:
                save(g.base/b/k/folder/t["id"]/"deferred.json",dict(reason=exc.reason))
                allowed.remove(t["id"])
    keep = exclusions()
    if not keep:
        raise PilotStopped("No shared training IDs in "+phase)
    for b,k,t,arm,folder,rule in jobs:
        if t["id"] in keep and not (g.base/b/k/folder/t["id"]/"result.json").is_file():
            raise PilotStopped("Incomplete training batch: "+folder+"/"+t["id"])
    print(phase, "shared training IDs",len(keep),"/",len(ids),flush=True)
    return keep


class Optimizer:
    def __init__(self, g, b):
        self.g, self.b = g, b
        self.root = g.base / b
        self.train = None

    def run(self, side, stage, optimizer=None):
        from suite_config import split

        g, b = self.g, self.b
        model = optimizer or g.args.optimizer
        suffix = "" if model == g.args.optimizer else "-" + model
        key = side + "-" + stage + suffix
        out = self.root / "opt" / key
        decision = out / "decision.json"
        if decision.exists():
            return read(decision)["winner"]
        if self.train is None:
            self.train = split(b, "train")
        train = self.train
        previous = {"co": "ut", "ut2": "co"}.get(stage)
        prev = self.run(side, previous, model) if previous else ""
        source = side + ("-" + previous + suffix if previous else "-prompt")
        data = self.root / "train"
        paired = (getattr(g.args,"stage",None)=="riskfull" and b in ("officebench","8qa")
                  and stage in ("ut","co"))
        if paired and stage=="co":
            prior=self.root/"opt"/(side+"-ut"+suffix)/"training-pairs.json"
            excluded=read(prior)["excluded"] if prior.exists() else {}
            train={tid:item for tid,item in train.items() if tid not in excluded}
            save(out/"inherited-exclusions.json",excluded)
        if paired or getattr(g, "dual", None):
            jobs = []
            for item in train.values():
                if stage in ("ut", "ut2"):
                    jobs.append((b, "train", item, "full", "full", {}))
                jobs.append(
                    (b, "train", item, source, source, {side: prev} if prev else {})
                )
            if paired:
                shared=common_training(g,jobs,out,"training-pairs")
                train={tid:train[tid] for tid in shared}
            else:
                g.dual.run(jobs)
        eligible = []
        for tid, item in train.items():
            if stage in ("ut", "ut2"):
                baseline = trajectory(g, b, "train", item, "full", "full")
            comp = trajectory(
                g, b, "train", item, source, source, {side: prev} if prev else {}
            )
            ok = (
                comp["success"]
                if stage == "co"
                else not comp["success"] and (stage == "solo" or baseline["success"])
            )
            if ok and comp["compressions"]:
                eligible.append(tid)
        if not eligible:
            raise PilotStopped(
                f"{b}/{key}: no eligible compressed training examples. Cannot report a learned rule."
            )
        feedback = []
        feedback_ids = []
        for tid in eligible:
            rejected=out/"feedback"/tid/"deferred.json"
            if paired and rejected.exists():
                continue
            q = critique(
                side,
                "ut" if stage == "ut2" else stage,
                tid,
                data / "full" / tid,
                data / source / tid,
            )
            try:
                feedback.append(g.ask(out / "feedback" / tid, "analysis", model, q))
            except TaskRejection as exc:
                if not paired:
                    raise
                save(rejected,dict(reason=exc.reason))
                continue
            feedback_ids.append(tid)
        eligible=feedback_ids
        if not eligible:
            raise PilotStopped("No usable feedback after training exclusions")
        rules = []
        old = template(b, side) + "\n" + prev
        goal = (
            "Eliminate redundant details without losing task success. Reduce tokens."
            if stage == "co"
            else "Avoid information loss, maximize downstream success and preserve exact reusable evidence."
        )
        for k in range(g.args.candidates):
            q = (
                f"Improve this {'history' if side == 'h' else 'observation'} compression guideline. {goal}\n"
                "Write only a reusable plain English addendum (max 220 words). No task IDs, actual answers, "
                "template variables or examples from the tasks. It must be self-contained relative to the original template. "
                "It replaces any previous addendum. Keep the original output format.\nOriginal guideline:\n"
                + old
                + "\nEvidence from training tasks:\n"
                + "\n".join(
                    crop(s, min(2500, 120000 // len(feedback))) for s in feedback
                )
                + f"\nAlternative {k + 1}. Produce a different strategy from these previous candidates:\n"
                + "\n".join(rules)
            )
            rules.append(g.ask(out / "candidates", "update", model, q))
        ids = eligible
        batches = []
        if paired or getattr(g, "dual", None):
            candidate_jobs = [
                    (
                        b,
                        "train",
                        train[tid],
                        side + "-candidate",
                        f"{key}-k{k + 1}",
                        {side: rule},
                    )
                    for k, rule in enumerate(rules)
                    for tid in ids
                ]
            if paired:
                ids=common_training(g,candidate_jobs,out,"candidate-pairs")
            else:
                g.dual.run(candidate_jobs)
        for k, rule in enumerate(rules):
            batches.append(
                [
                    trajectory(
                        g,
                        b,
                        "train",
                        train[tid],
                        side + "-candidate",
                        f"{key}-k{k + 1}",
                        {side: rule},
                    )
                    for tid in ids
                ]
            )
        weight = g.args.cost_weight if stage == "co" else 0
        winner, table = select(rules, batches, weight)
        save(
            decision,
            dict(
                winner=winner,
                optimizer=model,
                stage=stage,
                side=side,
                score_table=table,
                selection_ids=ids,
                feedback_ids=eligible,
                split="train",
                weight=weight,
            ),
        )
        return winner

    def guides(self, arm):
        parts = arm.split("-")
        if len(parts) < 2 or parts[1] not in ("ut", "ut2", "co", "solo", "alt"):
            return {}
        stage = parts[1]
        optimizer = None
        if stage == "alt":
            stage = "ut"
            optimizer = arm[len("h-alt-") :]
        return {
            s: self.run(s, stage, optimizer)
            for s in (("h", "o") if parts[0] == "both" else (parts[0],))
        }

    def export(self, side, plain=False):
        """Teacher pairs only. Never mine test trajectories for student training."""
        from suite_config import split, append

        arm = side + ("-prompt" if plain else "-ut")
        guide = self.guides(arm)
        out = self.root / "sft" / (side + "-plain" if plain else side)
        out.mkdir(parents=True, exist_ok=True)
        if (out / "manifest.json").exists():
            return
        count = {"agent": 0, "compressor": 0}
        for role in count:
            (out / (role + ".part")).write_text("")
        ids = []
        train = split(self.b, "train")
        if getattr(self.g, "dual", None):
            self.g.dual.run(
                [(self.b, "train", item, arm, arm, guide) for item in train.values()]
            )
        for tid, item in train.items():
            r = trajectory(self.g, self.b, "train", item, arm, arm, guide)
            if not r["success"]:
                continue
            ids.append(tid)
            for x in rows(self.root / "train" / arm / tid / "trace.jsonl"):
                role = x["role"]
                messages = x["messages"] + [dict(role="assistant", content=x["answer"])]
                append(out / (role + ".part"), dict(task_id=tid, messages=messages))
                count[role] += 1
        if min(count.values()) == 0:
            raise PilotStopped("No successful teacher examples for one or more roles.")
        for role in count:
            (out / (role + ".part")).replace(out / (role + ".jsonl"))
        save(
            out / "manifest.json",
            dict(counts=count, train_ids=ids, arm=arm, guide=guide),
        )
