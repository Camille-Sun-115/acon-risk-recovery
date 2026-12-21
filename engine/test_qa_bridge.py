"""Offline integration test with a real local index, no inference session."""
from suite_config import ROOT, MODEL, rows
from suite_runtime import Gateway, trajectory, attach_retriever
from types import SimpleNamespace
from pathlib import Path
from tempfile import TemporaryDirectory
import json

def main():
    from wiki_server import Retriever
    engine=Retriever()
    attach_retriever(engine)
    try:
        with TemporaryDirectory(dir=ROOT/'.tmp') as tmp:
            g=Gateway(SimpleNamespace(model=MODEL,mode='live'),Path(tmp))
            item=dict(id="offline",question="Who was Albert Einstein?; B; C; D; E; F; G; H",answer=list("abcdefgh"))
            for arm in ("full","h-prompt"):
                responses=iter(["search unavailable",'print(wikipedia_search(query="Albert Einstein",n_results=3))',
                                'final_answer("a;b;c;d;e;f;g;h")'])
                def respond(llm,prompt):
                    if llm.role=="compressor":
                        return "Search evidence: Albert Einstein."
                    return next(responses)
                g.request=respond
                r=trajectory(g,"8qa","test",item,arm,arm,{})
                turns=[x for x in rows(Path(tmp)/"8qa/test"/arm/"offline/trace.jsonl") if x["role"]=="agent"]
                assert "local 8-question" in turns[0]["messages"][0]["content"]
                assert "Invalid action" in turns[1]["messages"][-1]["content"]
                assert "Einstein" in turns[2]["messages"][-1]["content"]
                assert r["params"]["action_protocol"]=="wiki18-python-v1"
                assert r["searches"]==1 and r["score"]==r["f1"]==1 and r["steps"]==3, r
                print("PASS",arm,flush=True)
    finally:
        engine.close()
        attach_retriever(None)

if __name__=="__main__":
    main()
