from pathlib import Path
from kaggle import api
import time,datetime,json
job=Path(__file__).resolve().parent/'kaggle-transfer/pro2/hut-eval'
read=lambda p:json.loads(p.read_text(encoding='utf8'))
m=read(job/'kernel/kernel-metadata.json')
ref=m['id']
assert m['is_private'] and ref.startswith(api.config_values['username']+'/acon-hut-paired-') and ref.count('/')==1
for _ in range(720):
    try:
        state=api.kernels_status(ref).status.name.upper()
        status=dict(state=state,checked=datetime.datetime.now().isoformat(),kernel=ref)
        print(status,flush=True)
        (job/'status.json').write_text(json.dumps(status))
        if state=='COMPLETE':
            api.kernels_output(ref,str(job),file_pattern=r'.*hut_paired\.json$',quiet=True)
            res=read(job/'hut_paired.json')
            assert sorted(p['index'] for p in res['pairs'])==list(range(read(next((job.parent/'return/hut-8b').rglob('acon_metrics.json')))['valid_n']))
            for name in ['base','hut']:
                for field in ['length','limit','f1']:
                    avg=sum(p[name][field] for p in res['pairs'])/len(res['pairs'])
                    assert abs(res[name][field]-avg)<1e-6
                print('VERIFIED',name,res[name],flush=True)
            break
        if state not in ('QUEUED','RUNNING','INITIALIZING','PENDING'):
            (job/'run.log').write_text(str(api.kernels_logs(ref)),encoding='utf8')
            raise SystemExit(state)
    except AssertionError: raise
    except Exception as e: print(type(e).__name__,str(e)[:140],flush=True)
    time.sleep(60)
