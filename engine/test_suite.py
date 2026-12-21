import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch
import json
from pathlib import Path
from suite_config import (
    ROOT,
    BENCH,
    MODEL,
    THRESHOLDS,
    MAIN,
    append,
    read,
    save,
    rows,
    split,
    compression,
    template,
    verify,
)
from suite_runtime import Gateway, PilotStopped, ResponsesModel, fake, hooks, trajectory
from suite_opt import Optimizer, select
from suite_student import batch_item
from suite_env import local_office
from suite import report


class SuiteTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=ROOT)
        self.addCleanup(tmp.cleanup)
        self.g = Gateway(
            SimpleNamespace(
                mode="live", model=MODEL, optimizer=MODEL, max_calls=1, cost_weight=0.1, candidates=5
            ),
            Path(tmp.name),
        )
        self.path = self.g.base

    def test_source_and_official_splits(self):
        self.assertEqual(verify(), 802)
        for b in BENCH:
            self.assertFalse(set(split(b, "train")) & set(split(b, "test")))
            for s in "ho":
                self.assertIn("{{ task }}", template(b, s))

    def test_arms(self):
        for b, (h, o) in THRESHOLDS.items():
            for arm in MAIN[1:]:
                c = compression(b, arm, MODEL)
                self.assertEqual(c["history_summarization_threshold"], h)
                self.assertEqual(c["obs_summarization_threshold"], o)
            self.assertEqual(compression(b, "fifo", MODEL)["preserve_last_k_turns"], 5)
            self.assertEqual(compression(b, "retrieval", MODEL)["retrieve_turns"], 4)
        self.assertEqual(compression("appworld", "o-ut-512", MODEL)["obs_summarization_threshold"], 512)

    def test_local_baselines(self):
        from productive_agents.ctxopt.history_optimizer import HistoryRetriever, HistoryOptimizer
        from suite_runtime import CACHE, LOCAL_MODELS

        if not all((CACHE / n / "config.json").exists() for n in LOCAL_MODELS):
            self.skipTest("Download weights")
        conf = compression("appworld", "retrieval", MODEL)
        conf["history_prompt_dir"] = str(BENCH["appworld"] / "prompts/context_opt")
        pairs = [
            {"role": role, "content": f"{i} fruit apple"}
            for i in range(8)
            for role in ("assistant", "user")
        ]
        with hooks(self.g, "appworld", self.path, {}):
            retriever = HistoryRetriever(conf)
            self.assertEqual(len(retriever.retrieve(pairs[:-2], pairs[-2:], 4)), 8)
            text = "Keep the receipt number 8124 for the flight to London. " * 8
            short = HistoryOptimizer(conf).llmlingua_compress_context(text, 0.30)
            self.assertTrue(0 < len(short) < len(text))

    def test_overload_backoff(self):
        self.g.session = Mock()
        self.g.args.max_calls = 3
        llm = ResponsesModel(MODEL, "", self.g.session, self.path, "analysis")
        failure = "Responses request did not complete with usage (server_is_overloaded)."
        with patch.object(self.g.abort, "wait", return_value=False), patch.object(
            ResponsesModel, "generate",
            side_effect=[PilotStopped(failure), PilotStopped(failure), "ok"]
        ):
            self.assertEqual(self.g.request(llm, "hello"), "ok")
            self.assertEqual(self.g.calls, 3)
            self.assertEqual([(x["category"], x["wait"]) for x in rows(self.path / "network.jsonl")],
                             [("overload", 5), ("overload", 10)])
            with self.assertRaises(PilotStopped):
                self.g.request(llm, "over budget")

    def test_budget_and_request_log(self):
        self.g.session = Mock()
        llm = ResponsesModel(MODEL, "", self.g.session, self.path, "analysis")
        with patch.object(ResponsesModel, "generate", return_value="x"):
            self.assertEqual(self.g.request(llm, "hello"), "x")
            with self.assertRaises(PilotStopped):
                self.g.request(llm, "again")
        self.assertEqual(len(list(rows(self.path / "attempts.jsonl"))), 1)

    def test_live_guard_mock_transport(self):
        item = next(iter(split("officebench", "test").values()))
        self.g.session = Mock()

        def respond(obj, prompt):
            obj.total_requests += 1
            return fake("officebench", obj.role, obj.total_requests)

        with patch.object(ResponsesModel, "generate", respond):
            with self.assertRaises(PilotStopped):
                trajectory(self.g, "officebench", "test", item, "full", "full")
            self.assertFalse(list(self.path.rglob("result.json")))
            self.g.args.max_calls = 8
            result = trajectory(self.g, "officebench", "test", item, "full", "full")
            self.assertEqual(result["steps"], 3)
            self.assertTrue(result["success"])
            self.assertEqual(self.g.calls, 4)
            trajectory(self.g, "officebench", "test", item, "full", "full")
            self.assertEqual(self.g.calls, 4)
            report(self.path)
            self.assertEqual(read(self.path / "summary.json")["test"][0]["n"], 1)

    def test_reject_prior_account(self):
        self.g.args.profile = "pro2"
        for label in ("pilot", "pro2"):
            save(self.path / f"account-{label}.json", {"subject_hash": "same"})
        with patch("chatgpt_signin.STATE", self.path), patch("chatgpt_signin.sign_in", return_value=Mock()):
            with self.assertRaises(PilotStopped):
                self.g.login([MODEL])

    def stream_fixture(self, chunks):
        from unittest.mock import MagicMock
        self.g.session = MagicMock()
        stream = self.g.session.client.stream.return_value.__enter__.return_value
        stream.is_success = True
        stream.iter_lines.side_effect = chunks
        self.g.args.max_calls = 4
        return ResponsesModel(MODEL, "", self.g.session, self.path, "agent")

    def test_stream_recovery(self):
        response = dict(id="ok", status="completed", usage=dict(input_tokens=3,output_tokens=2),
                        output=[dict(type="message",content=[dict(type="output_text",text="ok")])])
        completed = "data:"+json.dumps(dict(type="response.completed",response=response))
        llm=self.stream_fixture([['data: {"type":"response.created"}','data: [DONE]'],
                                 ['data: {"type":"response.completed","response":{"id":"x"}}'],
                                 ['data: {"type":'],[completed]])
        with patch.object(self.g.abort,"wait",return_value=False):
            self.assertEqual(self.g.request(llm,"prompt"),"ok")
        self.assertEqual(self.g.calls,4)
        self.assertEqual([(r["category"],r["wait"]) for r in rows(self.path/"network.jsonl")],
                         [("missing_result",15),("missing_usage",45),("invalid_event",120)])
        self.assertEqual(len(list(rows(llm.log))),1)

    def test_stream_bounded(self):
        llm=self.stream_fixture([[]]*4)
        with patch.object(self.g.abort,"wait",return_value=False),self.assertRaises(PilotStopped):
            self.g.request(llm,"prompt")
        self.assertEqual([r["wait"] for r in rows(self.path/"network.jsonl")],[15,45,120,0])
        self.assertFalse(llm.log.exists())

    def test_stream_heartbeat(self):
        llm=self.stream_fixture([[": keepalive"]])
        self.g.args.max_calls=1
        with patch("responses_adapter.monotonic",side_effect=[0,241,241]),patch.object(
                self.g.abort,"wait",return_value=False),self.assertRaises(PilotStopped):
            self.g.request(llm,"prompt")
        self.assertEqual(self.g.calls,1)
        self.assertEqual([r["category"] for r in rows(self.path/"network.jsonl")],["stream_deadline","budget"])

    def test_invalid_prompt_no_retry(self):
        from responses_adapter import InvalidPrompt
        llm=self.stream_fixture([['data: {"type":"response.failed","response":{"error":{"code":"invalid_prompt"}}}']])
        with self.assertRaises(InvalidPrompt):
            self.g.request(llm,"prompt")
        self.assertEqual(self.g.calls,1)
        self.assertEqual([r["category"] for r in rows(self.path/"network.jsonl")],["invalid_prompt"])

    def test_invalid_response_bounded(self):
        from responses_adapter import InvalidResponse
        llm=self.stream_fixture([['data: {"type":"error","code":"invalid_response","param":"output","message":"private"}']]*2)
        with patch.object(self.g.abort,"wait",return_value=False),self.assertRaises(InvalidResponse):
            self.g.request(llm,"hello")
        log=list(rows(self.path/"network.jsonl"))
        self.assertEqual([(x["category"],x["wait"]) for x in log],[("invalid_response",15),("invalid_response",0)])
        self.assertEqual(log[0]["param"],"output")
        self.assertNotIn("private",str(log))

    def test_stream_no_quota_retry(self):
        llm=self.stream_fixture([['data: {"type":"error","error":{"code":"insufficient_quota"}}']])
        with self.assertRaises(PilotStopped):
            self.g.request(llm,"prompt")
        self.assertEqual(self.g.calls,1)
        self.assertEqual([r["category"] for r in rows(self.path/"network.jsonl")],["quota"])

    def test_sse_and_usage(self):
        self.g.session = Mock()
        r = Mock(is_success=True)
        msg = dict(type="message", content=[dict(type="output_text", text="ok")])
        response = dict(
            id="mock",
            output=[msg],
            model=MODEL,
            usage=dict(input_tokens=9, output_tokens=4, input_tokens_details={"cached_tokens": 2}),
        )
        r.iter_lines.return_value = [
            "data: " + json.dumps(dict(type="response.completed", response=response))
        ]
        with patch.object(self.g.session.client, "stream") as stream:
            stream.return_value.__enter__.return_value = r
            self.assertEqual(self.g.ask(self.path, "analysis", MODEL, "prompt"), "ok")
            self.assertEqual(self.g.ask(self.path, "analysis", MODEL, "prompt"), "ok")
            self.assertEqual(stream.call_count, 1)
        report(self.path)
        self.assertEqual(read(self.path / "summary.json")["usage"]["analysis"]["cached"], 2)

    def test_co_tradeoff(self):
        a = [dict(success=True, cost=100)]
        b = [dict(success=True, cost=30)]
        self.assertEqual(select(["a", "b"], [a, b], 0.1)[0], "b")
        self.assertEqual(select(["a", "b"], [a, [dict(success=False, cost=1)]], 0.1)[0], "a")

    def test_guidelines_and_export(self):
        opt = Optimizer(self.g, "8qa")
        train = {"a": {"id": "a"}, "b": {"id": "b"}}

        def simulate(g, b, kind, item, arm, folder, guides=None):
            self.assertEqual(kind, "train")
            path = g.base / b / kind / folder / item["id"]
            path.mkdir(parents=True, exist_ok=True)
            if not (path / "trace.jsonl").exists():
                for role in ("agent", "compressor"):
                    append(
                        path / "trace.jsonl",
                        dict(role=role, messages=[dict(role="user", content="data")], answer="test"),
                    )
            return dict(
                success=arm == "full" or arm.endswith("ut") or folder.endswith("k2"),
                cost=50,
                compressions=1,
            )

        with (
            patch("suite_config.split", return_value=train),
            patch("suite_opt.trajectory", side_effect=simulate),
            patch.object(self.g, "ask", side_effect=lambda *args: "rule " + str(len(args[-1]))) as ask,
        ):
            for arm in ("h-ut", "o-ut", "both-co", "h-solo", "h-ut2"):
                self.assertTrue(opt.guides(arm))
            opt.export("h")
            n = ask.call_count
            opt.guides("both-co")
            self.assertEqual(n, ask.call_count)
        self.assertEqual(read(opt.root / "sft/h/manifest.json")["counts"]["agent"], 2)
        self.assertEqual(len(read(opt.root / "opt/h-ut/decision.json")["score_table"]), 5)

    def test_student_loss_mask(self):
        tok = Mock(eos_token_id=3)
        tok.apply_chat_template.return_value = [1, 2]
        tok.encode.return_value = [5]
        example = batch_item(tok, [{"content": "x"}])
        self.assertEqual(example["labels"], [-100, -100, 5, 3])

    def test_office_isolation(self):
        env = SimpleNamespace(action=dict(app="shell", action="command", command="cat ../../private"))
        op = local_office(env, self.path)
        self.assertEqual(op("ignored")[0], 1)

    def test_office_real_read(self):
        from productive_agents.env.officebench import apps
        from openpyxl import Workbook

        data = self.path / "testbed/data"
        data.mkdir(parents=True)
        book = Workbook()
        book.active["A1"] = "Safe fixture"
        book.save(data / "sample.xlsx")
        env = SimpleNamespace(
            available_actions=apps.AVAILABLE_ACTIONS,
            action=dict(app="excel", action="read_file", file_path="testbed/data/sample.xlsx"),
        )
        code, res, _ = local_office(env, self.path)("ignored")
        self.assertEqual(code, 0)
        self.assertIn(b"Safe fixture", res)

    def test_office_shell(self):
        env = SimpleNamespace(action=dict(app="shell", action="command"))
        op = local_office(env, self.path)
        env.action["command"] = "cmd /c echo test"
        self.assertEqual(op("ignored")[0], 1)

    def test_office_task_writes_and_pdf(self):
        from suite_env import convert_text_pdf
        from docx import Document
        import pymupdf

        root = self.path / "testbed/data"
        root.mkdir(parents=True)
        env = SimpleNamespace(action=dict(app="shell", action="command"))
        op = local_office(env, self.path)
        for command in [
            "mkdir testbed/data/names",
            "echo Alice > ./data/user.txt",
            "mv user.txt names/next.txt",
            "cat /testbed/data/names/next.txt",
        ]:
            env.action["command"] = command
            code, result, _ = op("ignored")
            self.assertEqual(code, 0, result)
        self.assertIn(b"Alice", result)
        env.action["command"] = "rm ./data/names/next.txt"
        self.assertEqual(op("ignored")[0], 0)
        self.assertFalse((root / "names/next.txt").exists())
        doc = Document()
        doc.add_paragraph("Alice")
        doc.save(root / "input.docx")
        convert_text_pdf(root / "input.docx", root / "out.pdf")
        with pymupdf.open(root / "out.pdf") as pdf:
            self.assertIn("Alice", pdf[0].get_text())

    def test_qa_disk_index(self):
        import tarfile
        import io
        import struct
        from qa_prepare import expand

        data = b'{"id":"0","contents":"ABC"}\n{"id":"1","contents":"XYZ"}\n'
        with tarfile.open(self.path / "wiki-18.jsonl.gz", "w:gz") as f:
            info = tarfile.TarInfo("docs.jsonl")
            info.size = len(data)
            f.addfile(info, io.BytesIO(data))
        with patch("qa_prepare.DEST", self.path):
            expand(2)
        self.assertEqual((self.path / "wiki-18.jsonl").read_bytes(), data)
        self.assertEqual(
            struct.unpack("<QQ", (self.path / "offsets.bin").read_bytes()), (0, len(data) // 2)
        )

    def test_resume_and_account_isolation(self):
        from qa_python import VERSION
        self.g.smoke = True
        with patch("suite_env.run", side_effect=AssertionError("must skip")):
            d = self.path / "8qa/test/full/t1"
            save(
                d / "result.json",
                dict(
                    params=dict(
                        bench="8qa",
                        action_protocol=VERSION,
                        split="test",
                        id="t1",
                        arm="full",
                        model=MODEL,
                        smoke=True,
                        compression=None,
                        guides={},
                        student=None,
                    )
                ),
            )
            trajectory(self.g, "8qa", "test", dict(id="t1"), "full", "full")
            with self.assertRaises(PilotStopped):
                trajectory(self.g, "8qa", "test", dict(id="t1"), "fifo", "full")
            previous=read(d/"result.json")
            del previous["params"]["action_protocol"]
            save(d/"result.json",previous)
            with self.assertRaises(PilotStopped):
                trajectory(self.g,"8qa","test",dict(id="t1"),"full","full")
        with self.assertRaises(AssertionError):
            self.g.login([MODEL])


if __name__ == "__main__":
    unittest.main()
