"""Download immutable Search-R1 files and build an 8-byte random-access row index."""

import gzip
import os
import shutil
import tarfile
from contextlib import ExitStack
import hashlib
import json
import time
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
DEST = ROOT / ".wiki"


def jars():
    for lib in ["lucene-core", "lucene-analysis-common", "lucene-backward-codecs"]:
        path = DEST / f"{lib}-9.12.2.jar"
        url = (
            "https://maven-central.storage-download.googleapis.com/maven2/org/apache/lucene/"
            + lib
            + "/9.12.2/"
            + path.name
        )
        expected = urlopen(url + ".sha1", timeout=40).read().decode().strip().split()[0]
        if not path.exists():
            path.write_bytes(urlopen(url, timeout=60).read())
        if hashlib.sha1(path.read_bytes()).hexdigest() != expected:
            raise ValueError(path)


def chunks(url, file, size, expected):
    import concurrent.futures
    import requests

    block = 8 * 1024 * 1024
    part = file.with_suffix(file.suffix + ".part")
    mark = file.with_suffix(file.suffix + ".blocks")
    file.parent.mkdir(parents=True, exist_ok=True)
    seen = set(mark.read_text().split()) if mark.exists() and part.exists() else set()

    def one(start):
        end = min(size, start + block) - 1
        for i in range(6):
            try:
                r = requests.get(url, headers={"Range": f"bytes={start}-{end}"}, timeout=(20, 100))
                if (
                    r.status_code != 206
                    or r.headers.get("Content-Range") != f"bytes {start}-{end}/{size}"
                    or len(r.content) != end - start + 1
                ):
                    raise IOError(f"Bad range {start} HTTP {r.status_code}")
                return start, r.content
            except Exception:
                if i == 5:
                    raise IOError(f"Cannot download {file.name} at {start}") from None
                time.sleep(i + 1)

    with (
        part.open("r+b" if part.exists() else "w+b") as f,
        mark.open("a") as m,
        concurrent.futures.ThreadPoolExecutor(12) as pool,
    ):
        todo = [s for s in range(0, size, block) if str(s) not in seen]
        for j in range(0, len(todo), 16):
            for start, buf in pool.map(one, todo[j : j + 16]):
                f.seek(start)
                f.write(buf)
                f.flush()
                print(start, file=m, flush=True)
            print(file.name, "blocks", min(j + 16, len(todo)), "/", len(todo), flush=True)
    with part.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected:
            mark.write_text("")
            raise ValueError("Hash mismatch. Retry to replace the blocks.")
    part.replace(file)


def download(repo):
    from huggingface_hub import hf_hub_download

    manifest = json.loads((ROOT / (repo + ".json")).read_text())
    for x in manifest["files"]:
        name = x["rfilename"]
        if not (name.startswith("bm25/") or name == "wiki-18.jsonl.gz"):
            continue
        if ".." in Path(name).parts or Path(name).is_absolute():
            raise ValueError(name)
        file = DEST / name
        print(name, x["size"], flush=True)
        if x["size"] > 100000000 and not file.exists():
            chunks(
                "https://huggingface.co/datasets/PeterJinGo/"
                + repo
                + "/resolve/"
                + manifest["sha"]
                + "/"
                + name,
                file,
                x["size"],
                x["lfs"]["sha256"],
            )
        for i in range(4):
            try:
                if not file.exists() or file.stat().st_size != x["size"]:
                    hf_hub_download(
                        "PeterJinGo/" + repo,
                        name,
                        repo_type="dataset",
                        revision=manifest["sha"],
                        local_dir=DEST,
                        token=False,
                    )
                break
            except Exception:
                if i == 3:
                    raise
                time.sleep(3)
        if file.stat().st_size != x["size"]:
            raise ValueError(name)
        if "lfs" in x:
            with file.open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != x["lfs"]["sha256"]:
                    raise ValueError(name)
        elif hashlib.sha1(f"blob {x['size']}\0".encode() + file.read_bytes()).hexdigest() != x["blobId"]:
            raise ValueError(name)


def expand(expected=21015324):
    target = DEST / "wiki-18.jsonl"
    offsets = DEST / "offsets.bin"
    if target.exists() and offsets.exists() and offsets.stat().st_size == 8 * expected:
        return
    import numpy as np

    with ExitStack() as stack:
        raw = stack.enter_context(gzip.open(DEST / "wiki-18.jsonl.gz", "rb"))
        src = raw
        if raw.peek(512)[257:262] == b"ustar":
            archive = stack.enter_context(tarfile.open(fileobj=raw, mode="r|", bufsize=1024 * 1024))
            member = next(iter(archive))
            if not member.isfile() or not member.name.endswith(".jsonl"):
                raise ValueError("Unexpected archive member")
            src = stack.enter_context(archive.extractfile(member))
        out = stack.enter_context((DEST / "wiki.part").open("wb"))
        idx = stack.enter_context((DEST / "offsets.part").open("wb"))
        idx.write(bytes(8))
        last = 0
        while buf := src.read(4 * 1024 * 1024):
            if not out.tell() and int(json.loads(buf.split(b"\n", 1)[0])["id"]) != 0:
                raise ValueError("First doc ID must be 0")
            ends = np.flatnonzero(np.frombuffer(buf, dtype=np.uint8) == 10) + out.tell() + 1
            idx.write(ends.astype("<u8").tobytes())
            out.write(buf)
            if out.tell() // 1000000000 > last:
                last += 1
                print("corpus GB written", last, flush=True)
        if buf == b"" and len(ends) and ends[-1] == out.tell():
            idx.truncate(idx.tell() - 8)
        if idx.tell() not in (8 * expected, 8 * expected + 8):
            raise ValueError("Incomplete Wikipedia corpus")
    if (DEST / "offsets.part").stat().st_size != 8 * expected:
        raise ValueError("Wrong row count")
    (DEST / "wiki.part").replace(target)
    (DEST / "offsets.part").replace(offsets)


if __name__ == "__main__":
    DEST.mkdir(exist_ok=True)
    if not (DEST / "wiki-18.jsonl").exists() and shutil.disk_usage(DEST).free < 26000000000:
        raise SystemExit("Reserve 26 GB for wiki-18")
    os.environ.update(HF_HUB_DISABLE_XET="1", HF_HUB_DOWNLOAD_TIMEOUT="180", HF_HUB_DISABLE_TELEMETRY="1")
    jars()
    download("wiki-18-bm25-index")
    download("wiki-18-corpus")
    expand()
    print("Verified wiki-18 and Lucene.")
