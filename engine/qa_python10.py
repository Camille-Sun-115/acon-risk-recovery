"""Isolated 10-task Full A/B audit. Python via upstream SmolagentsEnv and Wiki-18."""
from suite_config import ROOT,MODEL,split,read,save,rows
from suite_runtime import Gateway,trajectory,PilotStopped,attach_retriever
from types import SimpleNamespace
from unittest.mock import patch
from tempfile import TemporaryDirectory
from pathlib import Path
from filelock import FileLock
import ast,re,sys,json,logging
from qa_python import VERSION, validate, run_python
from suite_dual import Dual

BASE=ROOT/'experiment-logs/qa-python10'
MAIN=ROOT/'suite-runs/pro2'
REF=MAIN/'interrupted/qa-json-v1/8qa/test/full'
def args(n):
    return SimpleNamespace(mode='live',model=MODEL,profile='pro2',stage='riskfull',max_calls=n)

def check():
    from wiki_server import Retriever
    engine=Retriever()
    attach_retriever(engine)
    try:
        with TemporaryDirectory(dir=ROOT/'.tmp') as tmp:
            g=Gateway(args(4),Path(tmp))
            seq=iter(['No search available','```python\nprint(wikipedia_search(query="Albert Einstein",n_results=3))\n```',
                      '```python\nfinal_answer("a;b;c;d;e;f;g;h")\n```'])
            g.request=lambda llm,prompt:next(seq)
            item=dict(id='offline',question='Albert Einstein?;b;c;d;e;f;g;h',answer=list('abcdefgh'))
            r=trajectory(g,'8qa','test',item,'full','full',{})
            t=list(rows(Path(tmp)/'8qa/test/full/offline/trace.jsonl'))
            assert 'Einstein' in t[-1]['messages'][-1]['content']
            assert r['searches']==r['invalid']==r['score']==r['f1']==1,r
            print('PASS offline real index, correction, scoring',flush=True)
    finally: engine.close()

def live():
    tasks=split('8qa','test')
    ids=list(tasks)[:10]
    for tid in ids:
        ref=read(REF/tid/'result.json')
        assert ref['params']['model']==MODEL and ref['params']['action_protocol']=='wiki18-json-v1'
    manifest=BASE/'ids.json'
    if manifest.exists():assert read(manifest)==ids
    else:save(manifest,ids)
    jobs=[('8qa','test',tasks[t],'full','full',{}) for t in ids if not (BASE/'8qa/test/full'/t/'result.json').exists()]
    if not jobs:return
    used=sum(1 for _ in rows(BASE/'attempts.jsonl'))
    total=sum(1 for _ in rows(MAIN/'attempts.jsonl'))+sum(1 for _ in rows(ROOT/'experiment-logs/request-audit/attempts.jsonl'))
    limit=min(330-used,250000-total-used)
    if limit<=0 or (MAIN/'pause.flag').exists():raise PilotStopped('Limit or pause')
    g=Gateway(args(limit),BASE)
    g.login({MODEL})
    dual=Dual(g)
    try:dual.run(jobs)
    finally:dual.close();g.session.client.close()

if __name__=='__main__':
    logging.disable(logging.INFO)
    BASE.mkdir(exist_ok=True,parents=True)
    with FileLock(str(BASE/'.lock'),timeout=0):
        if sys.argv[1:]==['--live']:live()
        else:check()
