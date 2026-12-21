"""Loopback-only Search-R1 compatible single-client BM25 service."""

import base64
import json
import struct
import subprocess
from http.server import HTTPServer, BaseHTTPRequestHandler
from qa_prepare import ROOT, DEST


class Retriever:
    def __init__(self):
        self.corpus = (DEST / "wiki-18.jsonl").open("rb")
        self.offsets = (DEST / "offsets.bin").open("rb")
        self.child = subprocess.Popen(
            ["java", "-Xmx2g", "-cp", str(DEST / "*"), str(ROOT / "WikiSearch.java"), str(DEST / "bm25")],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            encoding="utf8",
        )
        ready = self.child.stdout.readline()
        if (
            not ready.startswith("ready ")
            or int(ready.split()[1]) * 8 != (DEST / "offsets.bin").stat().st_size
        ):
            raise RuntimeError("Index/corpus size mismatch: " + ready)

    def close(self):
        self.child.stdin.close()
        self.child.terminate()
        self.child.wait(timeout=10)
        self.corpus.close()
        self.offsets.close()

    def search(self, q, k):
        code = base64.b64encode(q[:1200].encode()).decode()
        self.child.stdin.write(f"{k} {code}\n")
        self.child.stdin.flush()
        line = self.child.stdout.readline()
        if not line:
            raise RuntimeError("Lucene stopped")
        results = []
        for pair in line.split():
            idx, score = pair.split(":")
            self.offsets.seek(int(idx) * 8)
            self.corpus.seek(struct.unpack("<Q", self.offsets.read(8))[0])
            doc = json.loads(self.corpus.readline())
            if str(doc["id"]) != idx or not doc["contents"]:
                raise ValueError("Doc ID mismatch")
            results.append(dict(document=doc, score=float(score)))
        return results


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        if self.path != "/retrieve" or not 0 < int(self.headers.get("Content-Length", 0)) <= 64000:
            return self.send_error(400)
        try:
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            k = max(1, min(int(body["topk"]), 10))
            result = [engine.search(str(q), k) for q in body["queries"][:16]]
            data = json.dumps(dict(result=result)).encode()
        except Exception:
            return self.send_error(500)
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


if __name__ == "__main__":
    engine = Retriever()
    try:
        if not engine.search("Albert Einstein", 3):
            raise RuntimeError("No BM25 results")
        print("Search-R1 wiki-18 ready at 127.0.0.1:8005", flush=True)
        with HTTPServer(("127.0.0.1", 8005), Handler) as server:
            server.serve_forever()
    finally:
        engine.close()
