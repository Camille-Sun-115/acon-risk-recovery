import os
from stage_kaggle import base,read,save,read_data,scrub,digest
import json,re
dest=base/'batch5'
names=[]
for item in read(base/'manifest.json'):
    b,a,r=(item[k] for k in ('bench','arm','role'))
    if r!='compressor' or (b,a)==('appworld','h-ut'): continue
    body,key=read_data(base/'upload'/item['file'])
    assert key==item['sha256'] and body['meta']['split']=='train'
    for row in body['records']:
        for m in row['messages']: m['content']=scrub(re.sub(r'eyJ[\w-]{10,}\.[\w.=-]*','[redacted]',m['content']))
    body['meta']['redaction']='contact-v1'
    tag=digest(body)
    name='acon_'+tag[:16]+'.json'
    save(dest/'data'/name,dict(**body,sha256=tag))
    assert read_data(dest/'data'/name)[1]==tag
    names.append(name)
    print(b,a,name,len(body['records']))
assert len(names)==5
suffix=digest(names)[:8]
user=os.environ['KAGGLE_USERNAME']+'/'
dataset=user+'acon-five-private-'+suffix
save(dest/'data/dataset-metadata.json',dict(id=dataset,title='ACON Five Private '+suffix,isPrivate=True,licenses=[dict(name='other')]))
meta=read(base/'private-job/kernel/kernel-metadata.json')
meta.update(id=user+'acon-five-qwen3-'+suffix,title='ACON Five Qwen3 '+suffix,dataset_sources=[dataset])
save(dest/'kernel/kernel-metadata.json',meta)
nb=read(base/'private-job/kernel/train.ipynb')
cells=nb['cells']
cells[0]['source']=['# ACON · Five independent Qwen3-8B compressor runs']
cells[1]['source']=''.join(cells[1]['source']).replace(next((base/'private-job/data').glob('acon_*.json')).name,names[0]).splitlines(True)
cells[6]['source']=['## Independent adapters on available T4 devices']
src=''.join(cells[7]['source']).split('args=')[0]+'names='+repr(names)+'\n'+'''
from concurrent.futures import ThreadPoolExecutor
def run_lane(gpu,indices):
    for i in indices:
        matches=list(Path('/kaggle/input').rglob(names[i]))
        assert len(matches)==1
        data=matches[0]
        print("START",gpu,i,data.name,flush=True)
        args=[sys.executable,"-u",str(script),str(data),"--model",MODEL,"--max-len",str(MAX_LEN)]
        with subprocess.Popen(args,env=dict(env,CUDA_VISIBLE_DEVICES=str(gpu)),stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True) as proc:
            for line in proc.stdout:
                print(f"[{i}]",line.rstrip(),flush=True)
        print("EXIT",i,proc.returncode,flush=True)
lanes=[[0,1],[3,4,2]] if torch.cuda.device_count()>1 else [list(range(5))]
with ThreadPoolExecutor(len(lanes)) as pool:
    futures=[pool.submit(run_lane,g,idx) for g,idx in enumerate(lanes)]
    for task in futures: task.result()
print("Metrics",list(Path('/kaggle/working').glob('*/acon_metrics.json')))
'''
cells[7]['source']=src.splitlines(True)
for c in cells:
    if c['cell_type']=='code':
        compile(''.join(c['source']),'cell','exec')
        c.update(outputs=[],execution_count=None)
save(dest/'kernel/train.ipynb',nb)
save(dest/'names.json',names)
print(meta['id'])
