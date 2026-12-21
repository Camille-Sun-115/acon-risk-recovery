"""Read-only snapshots of completed tasks. No model requests."""

from pathlib import Path
from collections import Counter
import json, time, csv, sys

root = Path(__file__).resolve().parent
base = root / "suite-runs" / "pro2"
log = root / "experiment-logs"
log.mkdir(exist_ok=True)
path = log / "progress.csv"
while True:
    plan_path=base/"plan-b.json"
    plan=json.loads(plan_path.read_text(encoding="utf8")) if plan_path.exists() else {}
    target=plan.get("test",5505)
    counts = Counter()
    groups = {}
    for p in base.glob("*/test/*/*/result.json"):
        bench, _, arm, task, _ = p.relative_to(base).parts
        try:
            result = json.loads(p.read_text(encoding="utf8"))
        except (OSError, ValueError):
            continue
        if plan and arm not in plan["arms"].get(bench,[]):continue
        counts[bench] += 1
        groups.setdefault((bench, arm), {})[task] = result
    attempts = base / "attempts.jsonl"
    calls = 0
    last = {}
    if attempts.exists():
        with attempts.open(encoding="utf8") as f:
            for calls, line in enumerate(f, 1):
                try:
                    last = json.loads(line)
                except ValueError:
                    pass
    row = dict(
        time=time.strftime("%Y-%m-%d %H:%M:%S"),
        calls=calls,
        test=sum(counts.values()),
        target=target,
        appworld=counts["appworld"],
        officebench=counts["officebench"],
        qa=counts["8qa"],
        train=sum(1 for _ in base.glob("*/train/*/*/result.json")),
        current=last.get("path", ""),
        role=last.get("role", ""),
    )
    now = time.time()
    history = []
    if path.exists():
        with path.open(encoding="utf8") as source:
            for old in csv.DictReader(source):
                try:
                    age = now - time.mktime(
                        time.strptime(old["time"], "%Y-%m-%d %H:%M:%S")
                    )
                    if 0 < age <= 3600 and int(old["target"])==target:
                        history.append((age, old))
                except (KeyError, ValueError, TypeError):
                    continue
    with path.open("a", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        if not f.tell():
            writer.writeheader()
        writer.writerow(row)
    lines = [
        "# ACON 正式实验进度",
        "",
        f"更新时间 {row['time']}，已发起 {calls} 次请求，完成 {row['test']} / {target} 条测试轨迹。",
        "",
        "以下仅汇总已完成的测试轨迹。各组任务未对齐时不能直接比较。分数为 0 到 1，8QA 采用 EM。峰值输入单位为千 token。",
        "",
        "|基准|方法|已完成|分数|F1|平均步数|平均峰值输入|与 full 共有题数|共有题分差（本组减 full）|",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for (bench, arm), scores in sorted(groups.items()):
        full = groups.get((bench, "full"), {})
        common = scores.keys() & full.keys()
        delta = (
            sum(scores[t]["score"] - full[t]["score"] for t in common) / len(common)
            if common
            else None
        )
        diff = f"{delta:+.4f}" if delta is not None else "—"

        def avg(k, unit=1):
            vals = [s[k] for s in scores.values() if s.get(k) is not None]
            return f"{sum(vals) / len(vals) / unit:.4f}" if vals else "—"

        lines.append(
            f"|{bench}|{arm}|{len(scores)}|{avg('score')}|{avg('f1')}|{avg('steps')}|{avg('peak', 1000)}|{len(common)}|{diff}|"
        )
    from filelock import FileLock, Timeout

    try:
        with FileLock(root / ".suite.lock", timeout=0):
            state = "主程序未持有实验锁，可能已停止"
    except Timeout:
        state = "主程序持有实验锁"
    if attempts.exists():
        stamp = attempts.stat().st_mtime
        last_time = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(stamp))
        if time.time() - stamp > 600:
            state += "，超过 10 分钟未发起请求，请检查运行日志"
        lines[3:3] = [
            "",
            f"{state}。最近请求时间 {last_time}，任务 `{row['current']}`。已完成训练轨迹 {row['train']} 条。",
        ]
    if history:
        age, old = history[0]
        tests = row["test"] - int(old["test"])
        trains = row["train"] - int(old["train"])
        elapsed, prev = history[-1]
        rpm = (calls - int(prev["calls"])) * 60 / elapsed
        eta = (
            f"{(target - row['test']) * age / tests / 3600:.1f} 小时"
            if tests > 0 and age >= 600 and not trains
            else "暂不估计"
        )
        details = [
            f"近 {elapsed / 60:.1f} 分钟平均每分钟 {rpm:.1f} 次请求。过去 {age / 60:.0f} 分钟完成测试 {tests} 条、训练 {trains} 条。",
            f"按最近一小时内的测试速度估算，剩余测试约 {eta}。不含后续训练、停机和学生实验。",
        ]
        for lane in sorted(base.glob("lane-*.json")):
            d = json.loads(lane.read_text(encoding="utf8"))
            details.append(f"{lane.stem} 最近任务 · {d['task']}")
        network = base / "network.jsonl"
        if network.exists():
            try:
                last_event = json.loads(
                    network.read_text(encoding="utf8").splitlines()[-1]
                )
                details.append(
                    "最近异常 · "
                    + time.strftime(
                        "%m-%d %H:%M:%S", time.localtime(last_event["time"])
                    )
                    + f" · {last_event['category']} · "
                    + (f"计划等待 {last_event['wait']} 秒" if last_event['wait']
                       else "该次请求未自动重试，当前运行状态见上方")
                )
            except (IndexError, ValueError):
                pass
        lines[5:5] = ["", "  \n".join(details)]
    if plan:
        n=sum(1 for _ in base.glob("appworld/train/ba-explore/*/result.json"))
        status="已冻结" if (base/"appworld/ba/policy.json").exists() else "尚未冻结"
        lines[3:3]=["", f"方案 B · 控制器探索 {n}/90，策略{status}。下列计数仅含已完成任务。",""]
        if plan.get("pilot"):
            lines[4]="第二版主实验 168 题，包含原 30 题。第一版已停，固定规则继续作为对照。" if plan.get("risk_n")==168 else "第二版试跑 30 题。第一版自适应和盲预算已停，旧结果单独保留。"
        for arm in ("rba-pilot","h-ut-2048","h-ut-8192","o-ut-512","o-ut-2048","ba-fixed","ba-adaptive","ba-blind"):
            if arm not in plan["arms"]["appworld"]:continue
            group=groups.get(("appworld",arm),{})
            lines.append(f"- {arm}  {len(group)}/{plan.get("risk_n",30) if arm=="rba-pilot" else 168}")
            if (arm.startswith("ba-") or arm=="rba-pilot") and group:
                ref=groups.get(("appworld","h-ut"),{})
                common=group.keys() & ref.keys()
                diff=[group[t]["score"]-ref[t]["score"] for t in common]
                lines.append(f"  对齐 UT {len(common)} 题，挽回 {diff.count(1)}，回退 {diff.count(-1)}，平均补回 {sum(x['recovery_tokens'] for x in group.values())/len(group):.1f} token。")
    deferred = sorted(p.parent.relative_to(base).as_posix()
                      for p in base.glob("*/test/*/*/deferred.json")
                      if not (p.parent / "result.json").exists())
    if deferred:
        lines[3:3] = ["", f"**待处理 {len(deferred)} 条，未计入成绩**　" + "、".join(f"`{t}`" for t in deferred)]
    (log / "progress.md").write_text("\n".join(lines) + "\n", encoding="utf8")
    print(row, flush=True)
    if "--watch" not in sys.argv or row["test"] >= target:
        break
    time.sleep(120)
