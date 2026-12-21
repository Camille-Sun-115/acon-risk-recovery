"""Run paired trials on the official AppWorld test_normal partition."""

import argparse
import faulthandler
import importlib.metadata
import json
import os
import random
import sys
import uuid
from pathlib import Path
from unittest.mock import patch

from fetch_acon import REVISION, ROOT, SOURCE

MODEL = "gpt-6.1-terra"
SEED = 20261213
SPLIT = "test_normal"
ARMS = ("full_history", "history_compression")
BENCHMARK = SOURCE / "experiments/appworld"

os.environ["APPWORLD_ROOT"] = str(ROOT)
os.environ["TIKTOKEN_CACHE_DIR"] = str(ROOT / ".tokenizer-cache")
os.environ["IPYTHONDIR"] = str(ROOT / ".ipython")
sys.path[:0] = [str(ROOT), str(SOURCE / "src"), str(BENCHMARK)]


def choose_tasks(load_task_ids):
    rng = random.Random(SEED)
    tasks = []
    populations = {}
    for difficulty, sample_count in ((1, 3), (2, 3), (3, 4)):
        candidates = sorted(load_task_ids(SPLIT, difficulty=difficulty))
        populations[difficulty] = len(candidates)
        tasks.extend({"task_id": task_id, "difficulty": difficulty}
                     for task_id in rng.sample(candidates, sample_count))
    if sum(populations.values()) != 168:
        raise ValueError(f"Unexpected AppWorld split sizes: {populations}")
    return tasks, populations


def save_json(path, value):
    staging = path.with_suffix(".tmp")
    staging.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    staging.replace(path)


def execute_task(item, arm, directory, session, smoke):
    import yaml
    from productive_agents.env.appworld import AppWorldEnv, AppWorldEnvConfig
    from productive_agents.agents.appworld import AppWorldAgent
    from productive_agents.agents.unified_agent import UnifiedAgent
    from productive_agents.agents.utils import LLMManager
    from responses_adapter import ResponsesModel
    from run import load_experiment_config
    from run_all import load_base_config

    task_id = item["task_id"]
    max_steps = 5 if smoke else 50
    name = f"acon_pilot_{directory.parent.parent.name}_{arm}"
    directory.mkdir(parents=True, exist_ok=False)
    compression = None
    if arm == "history_compression":
        path = Path("configs/context_opt/gpt-4.1_history.yaml")
        compression = yaml.safe_load(path.read_text(encoding="utf-8"))
        compression["model"] = MODEL
        if smoke:
            compression["history_summarization_threshold"] = 1
    config = load_base_config(arm, MODEL, co_config=compression)
    config.update(experiment_name=name, debug_mode=False, max_iter=max_steps)
    environment = AppWorldEnv(config=AppWorldEnvConfig(experiment_name=name, max_interactions=max_steps))
    if smoke:
        class SmokeModel(ResponsesModel):
            def generate(self, prompt, **kwargs):
                self._build_messages(prompt)
                with self.log.open("a", encoding="utf-8") as log:
                    log.write(json.dumps({"role": self.role, "status": "smoke"}) + "\n")
                if self.role == "compressor":
                    return "### REASONING\nOffline smoke test.\n### COMPLETED\nNone."
                self.total_requests += 1
                return f"```python\nprint({self.total_requests}, apis.api_docs.show_app_descriptions())\n```"

    def actor(agent):
        agent.llm = make_model(MODEL, agent.system_message, "agent")

    def make_model(model, system_message, role):
        if model != MODEL:
            raise ValueError(f"Unexpected model in pilot: {model}")
        model_class = SmokeModel if smoke else ResponsesModel
        return model_class(model, system_message, session, directory, role)

    def compressor(model_name, key, system_message, lora_name=None):
        return make_model(model_name, system_message, "compressor")

    try:
        environment.reset(task_id=task_id)
        world = environment.world
        if os.name == "nt":
            # AppWorld's default cell deadline uses SIGALRM, which Windows lacks.
            cell_timeout = world.timeout_seconds
            world.timeout_seconds = None
            run_cell = world._shell_run_cell
            diagnostic_fd = sys.stderr.fileno()

            def windows_run_cell(code):
                faulthandler.dump_traceback_later(cell_timeout, file=diagnostic_fd, exit=True)
                try:
                    return run_cell(code)
                finally:
                    faulthandler.cancel_dump_traceback_later()

            world._shell_run_cell = windows_run_cell
        with patch.object(UnifiedAgent, "_initialize_llm", actor), patch.object(LLMManager, "create_llm", compressor):
            agent = AppWorldAgent(model_name=MODEL, key="", env=environment, debug_mode=False,
                                  task_config={"task_id": task_id, "split": SPLIT, "experiment_name": name},
                                  exp_config=load_experiment_config(config))
            result = agent.run(environment, max_iter=max_steps)
            score = environment.world.evaluate().to_dict(stats_only=True)
            agent.dump_history(str(directory))
            environment.dump_history(str(directory))
    finally:
        environment.close()
    save_json(directory / "result.json", {"task": item, "arm": arm, "official_score": score,
                                          "agent_result": result, "smoke": smoke})


def summarize(output, tasks, populations):
    pairs = []
    for task in tasks:
        costs = {}
        for arm in ARMS:
            directory = output / arm / task["task_id"]
            if not (directory / "result.json").is_file():
                break
            totals = {role: {"calls": 0, "uncached": 0, "cached": 0, "output": 0, "usd_reference": 0.0}
                      for role in ("agent", "compressor")}
            for line in (directory / "requests.jsonl").read_text(encoding="utf-8").splitlines():
                event = json.loads(line)
                usage = event["usage"]
                cached = (usage.get("input_tokens_details") or {}).get("cached_tokens", 0)
                row = totals[event["role"]]
                row["calls"] += 1
                row["uncached"] += usage["input_tokens"] - cached
                row["cached"] += cached
                row["output"] += usage["output_tokens"]
                tail = usage["input_tokens"] > 272_000
                row["usd_reference"] += ((usage["input_tokens"] - cached + .05 * cached) * (2 if tail else 1)
                                         + 5 * usage["output_tokens"] * (1.5 if tail else 1)) / 1_000_000
            costs[arm] = totals
        if len(costs) == len(ARMS):
            pairs.append({**task, "usage": costs})
    estimate = None
    if len(pairs) == len(tasks):
        estimate = 0.0
        for difficulty, population in populations.items():
            pair_costs = [sum(role["usd_reference"] for arm in pair["usage"].values() for role in arm.values())
                          for pair in pairs if pair["difficulty"] == difficulty]
            estimate += population * sum(pair_costs) / len(pair_costs)
    save_json(output / "summary.json", {
        "paired_tasks_complete": len(pairs), "paired_tasks_target": len(tasks), "pairs": pairs,
        "appworld_168_two_arms_standard_api_usd_reference": estimate,
        "note": "Reference API pricing for measured tokens, not ChatGPT plan debit. Excludes cache writes and guideline training.",
    })


def authenticate(auth, profile):
    import httpx
    from chatgpt_signin import APIKeySession, SignInError, sign_in

    target = "selected API project" if auth == "api-key" else "selected ChatGPT account"
    try:
        session = APIKeySession() if auth == "api-key" else sign_in(profile)
        if MODEL not in session.available_models():
            sys.exit(f"{MODEL} is unavailable to the {target}. No inference requests made.")
    except SignInError as exc:
        sys.exit(str(exc))
    except httpx.HTTPError as exc:
        sys.exit(f"Model check failed for the {target} ({type(exc).__name__}). No inference requests made.")
    return session


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("plan", "smoke", "check", "live"), required=True)
    parser.add_argument("--auth", choices=("chatgpt", "api-key"), default="chatgpt")
    parser.add_argument("--profile", default="pilot")
    parser.add_argument("--run-id", default="pilot")
    parser.add_argument("--resume", action="store_true", help="Retain interrupted logs and retry incomplete tasks.")
    args = parser.parse_args()
    if args.mode == "check":
        authenticate(args.auth, args.profile)
        print(f"{MODEL} is listed for {args.auth}. No inference requests made.")
        return
    if not args.run_id.isascii() or not args.run_id.replace("-", "").replace("_", "").isalnum():
        parser.error("Run ID must contain ASCII letters, digits, hyphens or underscores.")
    if not BENCHMARK.is_dir():
        parser.error("Verified ACON code is missing. Run fetch_acon.py first.")
    if os.name == "nt" and not sys.flags.utf8_mode:
        parser.error("Run Python with -X utf8. Some official AppWorld task data cannot be written with GBK.")
    os.chdir(BENCHMARK)
    from appworld import load_task_ids
    tasks, populations = choose_tasks(load_task_ids)
    manifest = {"source_revision": REVISION, "appworld": importlib.metadata.version("appworld"),
                "split": SPLIT, "stratum_sizes": populations, "sampling_seed": SEED, "tasks": tasks,
                "actor_and_history_compressor": MODEL,
                "compression_config": "configs/context_opt/gpt-4.1_history.yaml", "arms": ARMS}
    save_json(ROOT / "pilot_tasks.json", manifest)
    if args.mode == "plan":
        print(json.dumps(manifest, indent=2))
        return
    smoke = args.mode == "smoke"
    output = ROOT / "runs" / (f"smoke-{args.run_id}" if smoke else args.run_id)
    output.mkdir(parents=True, exist_ok=True)
    if smoke:
        tasks = tasks[:1]
        session = None
    else:
        auth_file = output / "authentication.json"
        if auth_file.exists():
            previous_auth = json.loads(auth_file.read_text(encoding="utf-8"))["method"]
        else:
            previous_auth = "chatgpt" if any(output.glob("*/*/")) else args.auth
        if previous_auth != args.auth:
            parser.error("This run ID already uses another authentication method. Set a new --run-id.")
        session = authenticate(args.auth, args.profile)
        save_json(auth_file, {"method": args.auth})
    try:
        for i, task in enumerate(tasks):
            order = ARMS if i % 2 == 0 else ARMS[::-1]
            for arm in order:
                directory = output / arm / task["task_id"]
                if (directory / "result.json").exists():
                    continue
                if directory.exists():
                    if not args.resume:
                        sys.exit(f"An attempt is incomplete at {directory}. Use --resume to save its logs and retry.")
                    archive = output / "interrupted"
                    archive.mkdir(exist_ok=True)
                    if not directory.resolve().is_relative_to(output.resolve()) or not archive.resolve().is_relative_to(output.resolve()):
                        sys.exit("Cannot archive a task outside the selected run directory.")
                    directory.rename(archive / f"{arm}-{task['task_id']}-{uuid.uuid4().hex[:8]}")
                print(f"{i + 1}/{len(tasks)} {task['task_id']} {arm}", flush=True)
                execute_task(task, arm, directory, session, smoke)
    finally:
        if not smoke:
            summarize(output, tasks, populations)


if __name__ == "__main__":
    main()
