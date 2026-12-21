"""Fetch the small, hash-verified subset of ACON needed for AppWorld."""

import concurrent.futures
import hashlib
import json
from pathlib import Path
from urllib.request import Request, urlopen


REVISION = "d63f9ae18959dc7215ff62899c94c5e8c56847ae"
ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "official-source" / f"acon-{REVISION}"


def fetch_file(entry):
    relative = entry["path"]
    destination = SOURCE / relative
    if destination.exists():
        contents = destination.read_bytes()
        digest = hashlib.sha1(f"blob {len(contents)}\0".encode() + contents).hexdigest()
        if digest == entry["sha"]:
            return
    url = f"https://raw.githubusercontent.com/microsoft/acon/{REVISION}/{relative}"
    with urlopen(Request(url, headers={"User-Agent": "ACON-AppWorld-Replication"}), timeout=30) as response:
        contents = response.read()
    digest = hashlib.sha1(f"blob {len(contents)}\0".encode() + contents).hexdigest()
    if digest != entry["sha"]:
        raise ValueError(f"Git object verification failed for {relative}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(contents)


if __name__ == "__main__":
    manifest = json.loads((ROOT / "acon-tree.json").read_text(encoding="utf-8"))
    if manifest["sha"] != REVISION or manifest["truncated"]:
        raise ValueError("Unexpected GitHub tree manifest.")
    prefixes = ("src/productive_agents/", "experiments/appworld/configs/", "experiments/appworld/prompts/")
    files = [entry for entry in manifest["tree"] if entry["type"] == "blob" and
             (entry["path"].startswith(prefixes) or entry["path"] in {
                 "LICENSE", "experiments/appworld/run.py", "experiments/appworld/run_all.py",
             })]
    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as pool:
        list(pool.map(fetch_file, files))
    print(f"Verified {len(files)} official files at {REVISION}.")
