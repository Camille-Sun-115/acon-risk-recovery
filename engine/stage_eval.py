import os
from stage_kaggle import base,read,save
from pathlib import Path
job=base/'hut-eval'
k=base/'private-job/kernel'
meta=read(k/'kernel-metadata.json')
suffix=meta['id'].split('-')[-1]
meta.update(kernel_sources=[meta['id']],id=os.environ['KAGGLE_USERNAME']+'/acon-hut-paired-'+suffix,title='ACON HUT Paired '+suffix)
nb=read(k/'train.ipynb')
cells=nb['cells']
cells[0]['source']=['# ACON · Paired generation on 24 held-out training examples']
cells[4]['source']=['## Evaluation script']
script=Path('eval_hut.py').read_text(encoding='utf-8-sig')
compile(script,'eval_hut.py','exec')
cells[5]['source']=["script=Path('/kaggle/working/eval_hut.py')\n","script.write_text("+repr(script)+")"]
cells[6]['source']=['## Compare decoded summaries']
src="""env=dict(os.environ,HF_HOME='/kaggle/temp/acon-hf',TOKENIZERS_PARALLELISM='false',HF_HUB_DISABLE_TELEMETRY='1')
n=min(2,torch.cuda.device_count())
procs=[subprocess.Popen([sys.executable,'-u',str(script),str(data),str(i),str(n)],env=env) for i in range(n)]
codes=[p.wait() for p in procs]
assert not any(codes),codes
pairs=sum([json.loads(Path(f'/kaggle/working/pairs{i}.json').read_text()) for i in range(n)],[])
assert sorted(p['index'] for p in pairs)==list(range(json.loads(next(Path('/kaggle/input').rglob('acon_metrics.json')).read_text())['valid_n']))
out=dict(pairs=sorted(pairs,key=lambda p:p['index']))
for name in ['base','hut']:
    out[name]={field:sum(p[name][field] for p in pairs)/len(pairs) for field in ['length','f1','limit']}
    print(name,out[name])
Path('/kaggle/working/hut_paired.json').write_text(json.dumps(out,indent=2))
"""
cells[7]['source']=src.splitlines(True)
for c in cells:
    if c['cell_type']=='code': compile(''.join(c['source']),'cell','exec')
save(job/'kernel/kernel-metadata.json',meta)
save(job/'kernel/train.ipynb',nb)
