from suite_config import ROOT, split, MODEL, rows
from suite_runtime import Gateway, ResponsesModel, PilotStopped, fake
from suite_dual import Dual
from responses_adapter import InvalidPrompt
from types import SimpleNamespace
from unittest.mock import patch, Mock
import tempfile, threading, httpx
from pathlib import Path


def main(benches=("appworld", "officebench")):
    with tempfile.TemporaryDirectory(dir=ROOT / ".tmp") as tmp:
        g = Gateway(SimpleNamespace(mode="live", model=MODEL, max_calls=140), Path(tmp))
        g.session = object()
        barrier = threading.Barrier(2, timeout=100)
        seen = {}

        def respond(model, prompt):
            key = model.log
            i = seen.get(key, 0) + 1
            seen[key] = i
            if i == 1:
                barrier.wait()
            model._update_token_usage(10, 5)
            if bench == "appworld":
                return "```python\napis.supervisor.complete_task(answer='test')\n```"
            return fake(bench, model.role, i)

        dual = Dual(g)
        try:
            with patch.object(ResponsesModel, "generate", respond):
                for bench in benches:
                    jobs = [
                        (bench, "test", item, "full", "full", {})
                        for item in list(split(bench, "test").values())[:2]
                    ]
                    result = dual.run(jobs)
                    count = g.calls
                    assert count and len(result) == 2
                    assert dual.run(jobs) == result and g.calls == count
                    print("PASS two lanes and checkpoint", bench, count, flush=True)
            g.args.stage = "riskfull"
            jobs = [("officebench","test",item,"h-prompt","h-prompt",{})
                    for item in list(split("officebench","test").values())[:4]]
            bad = g.base / "officebench/test/h-prompt" / jobs[0][2]["id"]
            def reject_one(model, prompt):
                if model.log.parent == bad:
                    raise InvalidPrompt("invalid_prompt")
                model._update_token_usage(10, 5)
                return fake("officebench",model.role,1+len(list(rows(model.log.parent/"trace.jsonl"))))
            with patch.object(ResponsesModel,"generate",reject_one):
                results = dual.run(jobs)
                assert results[0] is None and all(results[1:])
                assert (bad/"deferred.json").exists() and not (bad/"result.json").exists()
                assert not g.abort.is_set()
                count = g.calls
                assert dual.run(jobs) == results and g.calls == count
                print("PASS invalid prompt isolated without a score",flush=True)
                from suite_opt import common_training
                from suite_config import read
                items=list(split("officebench","train").values())[:3]
                out=g.base/"officebench/opt/h-ut"
                for phase,arms in [("training-pairs",["full","h-prompt"]),
                                   ("candidate-pairs",["h-ut-k1","h-ut-k2","h-ut-k3"])]:
                    bad=g.base/"officebench/train"/arms[1]/items[0]["id"]
                    jobs=[("officebench","train",t,"full",a,{}) for t in items for a in arms]
                    ids=common_training(g,jobs,out,phase)
                    assert ids==[t["id"] for t in items[1:]]
                    assert read(out/(phase+".json"))["excluded"]=={items[0]["id"]:{arms[1]:"invalid_prompt"}}
                    count=g.calls
                    assert common_training(g,jobs,out,phase)==ids and count==g.calls
                    print("PASS",phase,"and resume",flush=True)
        finally:
            dual.close()
        assert len(list(rows(g.base / "attempts.jsonl"))) == g.calls
        g.abort = Mock()
        g.abort.is_set.return_value = False
        g.abort.wait.return_value = False
        llm = ResponsesModel(MODEL, "", g.session, g.base, "agent")
        with patch.object(
            ResponsesModel,
            "generate",
            side_effect=[httpx.ConnectError("offline")] * 6 + ["ok"],
        ):
            assert g.request(llm, "hi") == "ok"
        for msg, category in [
            ("HTTP 429", "rate_limit"),
            ("HTTP 429 insufficient_quota", "quota"),
            ("HTTP 401", "auth"),
        ]:
            with patch.object(
                ResponsesModel, "generate", side_effect=PilotStopped(msg)
            ):
                try:
                    g.request(llm, "hi")
                    raise AssertionError
                except PilotStopped:
                    assert (
                        list(rows(g.base / "network.jsonl"))[-1]["category"] == category
                    )
        print("PASS retries and stop categories")


if __name__ == "__main__":
    main()
