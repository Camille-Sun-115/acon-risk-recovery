"""Read only the registered private job. Fetch its outputs when completed."""
from pathlib import Path
from kaggle import api
import json,time,sys,datetime,hashlib,math,re

base=Path(__file__).resolve().parent/'kaggle-transfer/pro2'
job=base/'private-job'
meta=json.loads((job/'kernel/kernel-metadata.json').read_text())
ref=meta['id']
assert meta['is_private'] and ref.startswith(api.config_values['username']+'/acon-hut-qwen3-8b-') and ref.count('/')==1
def poll():
    res=api.kernels_status(ref)
    state=res.status.name.upper()
    print(datetime.datetime.now(),state,flush=True)
    try:
        logs=str(api.kernels_logs(ref))
        if logs:
            (job/'run.log').write_text(logs,encoding='utf8')
            print(logs[-600:],flush=True)
    except Exception as e:
        print('Log access',type(e).__name__,flush=True)
    (job/'status.json').write_text(json.dumps(dict(state=state,checked=datetime.datetime.now().isoformat(),kernel=ref)),encoding='utf8')
    if state=='COMPLETE':
        dest=base/'return'/'hut-8b'
        dest.mkdir(exist_ok=True,parents=True)
        api.kernels_output(ref,str(dest),file_pattern=r'.*(acon_metrics\.json|adapter_model\.safetensors|adapter_config\.json)$',quiet=True)
        result=next(dest.rglob('acon_metrics.json'))
        metrics=json.loads(result.read_text(encoding='utf8'))
        packet=next((job/'data').glob('acon_*.json'))
        body=json.loads(packet.read_text(encoding='utf8'))
        key=body.pop('sha256')
        assert key==metrics['data_sha256']==hashlib.sha256(json.dumps(body,ensure_ascii=False,sort_keys=True).encode()).hexdigest()
        assert metrics['meta']==body['meta'] and not metrics['trial'] and metrics['updates']>0
        assert metrics['model']=='Qwen/Qwen3-8B' and math.isfinite(metrics['loss_after'])
        assert not set(metrics['train_task_pool']).intersection(metrics['valid_task_pool'])
        assert (result.parent/'adapter/adapter_model.safetensors').stat().st_size>1024
        print('VERIFIED',metrics['loss_before'],metrics['loss_after'],flush=True)
        return True
    if state not in ('RUNNING','QUEUED','INITIALIZING','PENDING'):
        print(str(getattr(res,'failure_message',''))[:250])
        raise SystemExit(1)
    return False

if __name__=='__main__':
    for n in range(720 if '--watch' in sys.argv else 1):
        try:
            if poll(): break
        except Exception as exc:
            print(type(exc).__name__,str(exc)[:140],flush=True)
            if '--watch' not in sys.argv or isinstance(exc,(AssertionError,StopIteration)): raise
        if '--watch' in sys.argv: time.sleep(60)
