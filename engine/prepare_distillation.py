"""Export existing successful teacher turns only, without new model requests."""
from suite_config import ROOT, REVISION, read, save, split, append, rows
from kaggle_pack import collect,digest,sample_ids
from kaggle_qlora import read_data
import csv
from pathlib import Path

BASE=ROOT/'suite-runs/pro2'
OUT=ROOT/'kaggle-transfer/pro2'

def main():
    cfg=read(BASE/'run.json')
    assert cfg['revision']==REVISION
    summary=[]
    for b in ('appworld','officebench','8qa'):
        tr=split(b,'train')
        assert not set(tr).intersection(split(b,'test'))
        for arm in (['h-ut','o-ut','h-prompt','o-prompt'] if b=='appworld' else ['h-ut']):
            root=BASE/b
            side=arm[0]
            name=side if arm.endswith('ut') else side+'-plain'
            guide={side:read(root/'opt'/arm/'decision.json')['winner']} if arm.endswith('ut') else {}
            ids=sample_ids(tr,0)
            if b!='appworld':
                for stage in ('h-ut','h-co'):
                    keep=set(read(root/'opt'/stage/'training-pairs.json')['retained_ids'])
                    ids=[i for i in ids if i in keep]
            for i in ids:
                r=read(root/'train'/arm/i/'result.json')
                if r['params']['guides']!=guide:raise ValueError((b,arm,i))
                if b=='8qa':assert r['params']['action_protocol']=='wiki18-python-v1'
            dest=root/'sft'/name
            dest.mkdir(parents=True,exist_ok=True)
            counts={}
            for role in ('compressor','agent'):
                data,info=collect(BASE,b,arm,role,ids,cfg)
                assert not info.get('missing') and info['usable_tasks']>=2
                counts[role]=len(data)
                tasks=sorted({x['task_id'] for x in data})
                assert set(tasks)<=set(ids)
                meta=dict(benchmark=b,arm=arm,role=role,teacher=cfg['model'],revision=REVISION,split='train',counts=info)
                body=dict(meta=meta,records=data)
                key=digest(body)
                packet=OUT/'upload'/('acon_'+key[:16]+'.json')
                save(packet,dict(**body,sha256=key))
                assert read_data(packet)[1]==key
                path=dest/(role+'.jsonl')
                if path.exists():
                    assert list(rows(path))==data
                else:
                    tmp=path.with_suffix('.part')
                    tmp.write_text('',encoding='utf8')
                    for x in data:append(tmp,x)
                    tmp.replace(path)
                summary.append(dict(bench=b,arm=arm,role=role,planned=len(tr),included=len(ids),tasks=len(tasks),examples=len(data),file=packet.name,sha256=key))
                print(b,arm,role,len(tasks),len(data),packet.name,flush=True)
                if role=='agent': agent_ids=tasks
                del body,data
            save(dest/'manifest.json',dict(counts=counts,train_ids=agent_ids,arm=arm,guide=guide,
                excluded_ids=sorted(set(tr)-set(ids)),source='pro2/train'))
            save(OUT/'manifest.json',summary)
    with (OUT/'manifest.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
if __name__=='__main__':main()
