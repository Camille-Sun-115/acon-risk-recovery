"""Offline bridge tests. No real traces or external services."""

import csv
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import kaggle_pack as pack
import kaggle_qlora as training
from suite_config import REVISION, ROOT, append, read, save
from suite import work


def run():
    import torch
    from peft import LoraConfig, get_peft_model
    from test_student import tiny

    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory(dir=ROOT) as t:
        root = Path(t)
        base = root / "suite-runs" / "demo"
        cfg = dict(revision=REVISION, model="fixture")
        save(base / "run.json", cfg)
        ids = {f"train_{i}": dict(id=f"train_{i}") for i in range(12)}

        def split(b, k):
            return ids if k == "train" else {"test_0": {}}

        def capture(g, b, kind, item, arm, folder, guides):
            assert kind == "train" and item["id"] in ids and arm == "h-prompt"
            out = base / b / kind / folder / item["id"]
            save(
                out / "result.json",
                dict(
                    success=True,
                    params=dict(
                        id=item["id"],
                        model="fixture",
                        split=kind,
                        arm=arm,
                        bench=b,
                        guides=guides,
                        smoke=False,
                        student=None,
                    ),
                ),
            )
            for role in ("agent", "compressor"):
                append(
                    out / "trace.jsonl",
                    dict(role=role, messages=[dict(role="user", content="keep")], answer="ID"),
                )

        args = SimpleNamespace(stage="collect", arm="h-prompt", train_count=10)
        with patch("suite.split", side_effect=split), patch("suite_dual.trajectory", side_effect=capture):
            work(SimpleNamespace(args=args, base=base), "appworld", {})
        with patch.object(pack, "ROOT", root), patch.object(pack, "split", side_effect=split):
            pack.package("demo", "appworld", "h-prompt", "compressor", 10, "pack")
        transfer = root / "kaggle-transfer/demo"
        data = next((transfer / "upload").glob("*.json"))
        packet, key = training.read_data(data)
        assert len(packet["records"]) == 10
        assert "sensitive" not in pack.clean('{"password": "sensitive"}')
        assert "sensitive" not in pack.clean("Bearer sensitive")
        model, tok = tiny(None)
        model = get_peft_model(
            model, LoraConfig(task_type="CAUSAL_LM", r=4, target_modules=["q_proj", "v_proj"])
        )
        train, valid, tids, vids, *_ = training.features(tok, packet["records"], 2048)
        assert not set(tids) & set(vids) and len(vids) == 2
        out = transfer / "return/demo"
        out.mkdir(parents=True)
        stats = training.fit(model, train, valid, False, out)
        assert stats["updates"] == 6 and (out / "adapter/adapter_model.safetensors").exists()
        save(
            out / "acon_metrics.json",
            dict(
                **stats,
                data_sha256=key,
                meta=packet["meta"],
                model="tiny",
                trial=False,
                train_n=len(train),
                valid_n=len(valid),
                truncated=0,
                skipped=0,
                max_len=2048,
            ),
        )
        pack.results(transfer)
        with (transfer / "kaggle_scores.csv").open(encoding="utf-8-sig") as f:
            assert next(csv.DictReader(f))["train_n"] == "8"
        obj = read(data)
        obj["records"][0]["task_id"] = "altered"
        save(data, obj)
        try:
            training.read_data(data)
        except ValueError:
            pass
        else:
            raise AssertionError("Changed data accepted")
        first = base / "appworld/train/h-prompt" / pack.sample_ids(ids, 10)[0] / "result.json"
        r = read(first)
        r["params"]["split"] = "test"
        save(first, r)
        try:
            pack.collect(base, "appworld", "h-prompt", "compressor", pack.sample_ids(ids, 10), cfg)
        except ValueError:
            pass
        else:
            raise AssertionError("Test split accepted")
        nb = read(ROOT / "ACON_Kaggle_T4.ipynb")
        for c in nb["cells"]:
            if c["cell_type"] == "code":
                compile("".join(c["source"]), "cell", "exec")
        assert (ROOT / "kaggle_qlora.py").read_text(encoding="utf8") in "".join(nb["cells"][5]["source"])
        print(
            "PASS: train only, role filter, validation split, tiny CPU LoRA, result import, hash checks, notebook"
        )


if __name__ == "__main__":
    run()
