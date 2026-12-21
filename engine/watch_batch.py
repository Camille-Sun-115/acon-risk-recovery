from pathlib import Path
from kaggle import api
import datetime,sys,time,json,hashlib,math,subprocess
base=Path(__file__).resolve().parent/'kaggle-transfer/pro2'
job=base/'batch5'
def read(p): return json.loads(p.read_text(encoding='utf8'))
meta=read(job/'kernel/kernel-metadata.json')
ref=meta['id']
assert meta['is_private'] and ref.startswith(api.config_values['username']+'/acon-five-qwen3-') and ref.count('/')==1
def poll():
    try:
        state=api.kernels_status(ref).status.name.upper()
    except ValueError as exc:
        if 'kernels.get' not in str(exc): raise
        print(datetime.datetime.now(),'Kaggle status access denied, retry in 60 seconds',flush=True)
        return False
    status=dict(state=state,checked=datetime.datetime.now().isoformat(),kernel=ref)
    print(status,flush=True)
    (job/'status.json').write_text(json.dumps(status))
    if state in ('RUNNING','QUEUED','INITIALIZING','PENDING'): return False
    logs=api.kernels_logs(ref)
    if logs: (job/'run.log').write_text(str(logs),encoding='utf8')
    if state!='COMPLETE': raise SystemExit(state)
    dest=base/'return'/'five'
    dest.mkdir(parents=True,exist_ok=True)
    api.kernels_output(ref,str(dest),file_pattern=r'.*(acon_metrics\.json|adapter_model\.safetensors|adapter_config\.json)$',quiet=True)
    seen=set()
    for path in dest.rglob('acon_metrics.json'):
        m=read(path)
        tag=m['data_sha256']
        packet=job/'data'/('acon_'+tag[:16]+'.json')
        body=read(packet)
        assert body.pop('sha256')==tag==hashlib.sha256(json.dumps(body,ensure_ascii=False,sort_keys=True).encode()).hexdigest()
        assert m['meta']==body['meta'] and m['updates']>0 and not m['trial'] and m['epochs']==3
        assert m['model']=='Qwen/Qwen3-8B' and math.isfinite(m['loss_after'])
        assert not set(m['train_task_pool']).intersection(m['valid_task_pool'])
        assert (path.parent/'adapter/adapter_model.safetensors').stat().st_size>1024
        assert read(path.parent/'adapter/adapter_config.json')['r']==16
        seen.add(packet.name)
        print('VERIFIED',packet.name,m['loss_before'],m['loss_after'],flush=True)
    subprocess.run([str(base.parents[1]/'.venv/Scripts/python.exe'),'-X','utf8','kaggle_pack.py','results','--run-id','pro2'],check=True)
    missing=set(read(job/'names.json'))-seen
    if missing: raise SystemExit('Missing '+repr(missing))
    return True
for _ in range(720):
    try:
        if poll(): break
    except (AssertionError,ValueError): raise
    except Exception as exc: print(type(exc).__name__,str(exc)[:150],flush=True)
    time.sleep(60)
