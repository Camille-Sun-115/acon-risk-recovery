import io
import zipfile
import shutil
import subprocess
from urllib.request import urlopen
import sys
import hashlib
from pathlib import Path
from suite_config import SOURCE, ROOT, REVISION, read, verify, BENCH, split


def setup():
    if not all(
        (SOURCE / e["path"]).is_file() for e in read(ROOT / "acon-tree.json")["tree"] if e["type"] == "blob"
    ):
        raw = urlopen("https://codeload.github.com/microsoft/acon/zip/" + REVISION, timeout=120).read()
        z = zipfile.ZipFile(io.BytesIO(raw))
        for e in read(ROOT / "acon-tree.json")["tree"]:
            if e["type"] != "blob":
                continue
            dest = (SOURCE / e["path"]).resolve()
            if not dest.is_relative_to(SOURCE.resolve()):
                raise ValueError(dest)
            block = z.read("acon-" + REVISION + "/" + e["path"])
            if hashlib.sha1(f"blob {len(block)}\0".encode() + block).hexdigest() != e["sha"]:
                raise ValueError("Unexpected Git blob " + e["path"])
            if not dest.exists():
                dest.parent.mkdir(exist_ok=True, parents=True)
                dest.write_bytes(block)
    verify()
    import appworld
    import tiktoken

    if not (Path(appworld.__file__).parent / "apps" / "amazon" / "apis.py").is_file():
        subprocess.run(
            [sys.executable, "-X", "utf8", "-m", "appworld.cli", "install"], check=True, cwd=ROOT
        )
    if not (ROOT / "data/datasets/test_normal.txt").exists():
        subprocess.run(
            [sys.executable, "-X", "utf8", "-m", "appworld.cli", "download", "data"], check=True, cwd=ROOT
        )
    for name in ("o200k_base", "cl100k_base"):
        tiktoken.get_encoding(name)


def doctor():
    from suite_runtime import LOCAL_MODELS, CACHE
    from suite import ensure_retriever

    print("Verified Git objects:", verify())
    for b in BENCH:
        tr, te = split(b, "train"), split(b, "test")
        if set(tr) & set(te):
            raise AssertionError("Overlap")
        print(b, len(tr), len(te), "disjoint")
    for k in LOCAL_MODELS:
        print(
            k,
            "ready"
            if any((CACHE / k / name).exists() for name in ("model.safetensors", "pytorch_model.bin"))
            else "run -Mode Weights",
        )
    print("Java:", shutil.which("java"))
    print(
        "Wiki files:",
        all((ROOT / ".wiki" / x).exists() for x in ["bm25/segments_1", "wiki-18.jsonl", "offsets.bin"]),
    )
    try:
        ensure_retriever()
        print("8QA retrieval online")
    except SystemExit as e:
        print(e)
    import torch

    print("GPU training environment:", torch.cuda.is_available() and torch.cuda.is_bf16_supported())
    print("Disk free (GiB):", round(shutil.disk_usage(ROOT).free / 2**30, 1))


if __name__ == "__main__":
    if "--doctor" not in sys.argv:
        setup()
    doctor()
