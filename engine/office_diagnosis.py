"""Small, isolated OfficeBench request audit. Default offline. No model output is executed."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from datetime import datetime
from collections import Counter
import hashlib, json, sys, time, re
import httpx
from filelock import FileLock
from suite_config import ROOT, MODEL, split, rows, read, save, append
from suite_runtime import Gateway, trajectory
from responses_adapter import ResponsesModel, RESOURCE

BASE = ROOT/'suite-runs/pro2'
TEST = BASE/'officebench/test'
OUT = ROOT/'experiment-logs/request-audit'
CAP = 6

class Captured(BaseException):
    pass

def digest(data):
    return hashlib.sha256(data).hexdigest()

def payload(msgs):
    # Use the same parent-side adapter as suite_dual, with a local-only transport.
    result = []
    def capture(req):
        assert req.method=='POST' and str(req.url)==RESOURCE+'/responses'
        result.append(req.content)
        raise Captured
    with httpx.Client(transport=httpx.MockTransport(capture),trust_env=False) as client:
        model=ResponsesModel(MODEL,'',SimpleNamespace(client=client,headers=lambda:{}),OUT,'agent')
        model._build_messages=lambda x:x
        try:
            model.generate(msgs)
        except Captured:
            pass
    return result[0]

def replay(folder,arm,tid,prior):
    # Only replay already recorded benchmark actions in a disposable testbed.
    g=Gateway(SimpleNamespace(mode='live',model=MODEL),folder)
    seen=[]
    def step(llm,prompt):
        msgs=llm._build_messages(prompt)
        idx=len(seen)
        seen.append(msgs)
        if llm.role!='agent':
            raise RuntimeError('Unexpected compressor')
        if idx==len(prior):
            raise Captured
        if msgs!=prior[idx]['messages'] or prior[idx]['role']!='agent':
            raise RuntimeError(f'History mismatch {tid} at step {idx+1}')
        return prior[idx]['answer']
    g.request=step
    try:
        trajectory(g,'officebench','test',split('officebench','test')[tid],arm,arm,{})
    except Captured:
        return seen[-1]
    raise RuntimeError('No next request')

def prepare():
    cases={}
    records={}
    def add(label,tid,arm,msgs,step):
        raw=payload(msgs)
        cases[label]=raw
        records[label]=dict(task=tid,arm=arm,step=step,sha256=digest(raw),size=len(raw),
            roles=[m['role'] for m in msgs],last_sha256=digest(msgs[-1]['content'].encode()))
    with TemporaryDirectory(dir=ROOT/'.tmp') as tmp:
        for arm in ['full','h-prompt']:
            tid='1-3_4'
            first=replay(Path(tmp),arm,tid,[])
            stored=next(rows(TEST/'full'/tid/'trace.jsonl'))['messages']
            assert first==stored
            add(arm,tid,arm,first,1)
        assert cases['full']==cases['h-prompt']
        for tid,n in [('2-16_0',5),('2-41_0',7)]:
            seq=list(rows(TEST/'h-prompt'/tid/'trace.jsonl'))
            assert len(seq)==n
            msgs=replay(Path(tmp),'h-prompt',tid,seq)
            add(tid,tid,'h-prompt',msgs,n+1)
            ref=list(rows(TEST/'full'/tid/'trace.jsonl'))[n]['messages']
            add(tid+'-ref',tid,'full',ref,n+1)
            records[tid]['same_last_as_full']=msgs[-1]==ref[-1]
        control=next(rows(TEST/'h-prompt/1-3_0/trace.jsonl'))['messages']
        add('control','1-3_0','h-prompt',control,1)
    if (OUT/'attempts.jsonl').exists():
        if read(OUT/'offline.json')!=records:
            raise RuntimeError('Reconstruction changed. Existing audit preserved.')
    else:
        save(OUT/'offline.json',records)
    for k,v in records.items():
        print(k,v['size'],v['sha256'][:16],v.get('same_last_as_full',''),flush=True)
    return cases

def record_error(r,evt):
    response=evt.get('response') or {}
    obj=response.get('error') or response.get('incomplete_details') or evt.get('error') or evt
    if not isinstance(obj,dict): obj={}
    msg=str(obj.get('message') or evt.get('message') or '')
    # Retain only a bounded error description, never headers, tokens or generated text.
    msg=re.sub(r'(?i)(bearer\s+|sk-|eyJ)[\w.\-]+','[redacted]',msg)
    r.update(code=obj.get('code') or obj.get('reason'),param=obj.get('param'),
             message=msg[:500],error_type=obj.get('type'),keys=sorted(evt.keys()))

def probe(session,raw,label):
    start=time.monotonic()
    r=dict(label=label,sha256=digest(raw),time=datetime.now().isoformat(),terminal='no_terminal')
    counts=Counter()
    with session.client.stream('POST',RESOURCE+'/responses',headers=session.headers(),
            json=json.loads(raw),timeout=httpx.Timeout(180,connect=25)) as resp:
        assert resp.request.content==raw
        r.update(http=resp.status_code,request_id=resp.headers.get('x-request-id'))
        if not resp.is_success:
            r['terminal']='http_error'
            try: record_error(r,json.loads(resp.read()))
            except ValueError: pass
        else:
            for line in resp.iter_lines():
                if time.monotonic()-start>240: break
                if not line.startswith('data:'): continue
                data=line[5:].strip()
                if data=='[DONE]': break
                if not data: continue
                obj=json.loads(data)
                kind=obj.get('type','unknown')
                counts[kind]+=1
                if kind not in ('response.failed','response.incomplete','error','response.completed'):
                    continue
                r['terminal']=kind
                response=obj.get('response') or {}
                usage=response.get('usage') or {}
                r.update(tokens={k:usage.get(k) for k in ('input_tokens','output_tokens')},
                         model=response.get('model'),status=response.get('status'))
                if kind!='response.completed':
                    record_error(r,obj)
                else:
                    r['has_text']=any(p.get('type')=='output_text' and bool(p.get('text','').strip())
                        for item in response.get('output',[]) for p in item.get('content',[]))
                break
    r.update(events=dict(counts),elapsed=round(time.monotonic()-start,2))
    return r

def live(cases):
    from chatgpt_signin import STATE
    assert (STATE/'account-pro2.json').is_file()
    attempts=OUT/'attempts.jsonl'
    if attempts.exists(): raise SystemExit('One audit already started. No duplicate requests.')
    if sum(1 for _ in rows(BASE/'attempts.jsonl'))+CAP>250000: raise SystemExit('Budget reached')
    g=Gateway(SimpleNamespace(mode='live',profile='pro2',model=MODEL,max_calls=CAP),OUT)
    g.login({MODEL})
    try:
        # One control, one exact A/B pair, two error contexts and one earlier full history.
        for label in ['control','full','2-16_0','h-prompt','2-16_0-ref','2-41_0']:
            if (BASE/'pause.flag').exists(): break
            obj=ResponsesModel(MODEL,'',g.session,OUT/label,'agent')
            g._reserve(obj)
            r=probe(g.session,cases[label],label)
            append(OUT/'live.jsonl',r)
            print(label,r['terminal'],r.get('code'),r['elapsed'],flush=True)
            if r['http'] not in (200,400) or (r['terminal']!='response.completed'
                    and r.get('code') not in ('invalid_prompt','invalid_response')): break
            if label=='control' and r['terminal']!='response.completed': break
            time.sleep(2)
    finally:
        g.session.client.close()

if __name__=='__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    with FileLock(str(OUT/'.lock'),timeout=0):
        cases=prepare()
        if sys.argv[1:]==['--live']: live(cases)
