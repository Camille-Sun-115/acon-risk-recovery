"""Offline paired assessment on the intersection of all completed AppWorld arms."""
from suite_config import ROOT, read, rows
from ba_control import ARMS, BUDGET, UNIT
from statistics import mean
import csv
root=ROOT/'suite-runs/pro2/appworld/test'
arms=('h-ut',)+ARMS
groups={a:{p.parent.name:p for p in (root/a).glob('*/result.json')} for a in arms}
ids=sorted(set.intersection(*(set(d) for d in groups.values())))
fields='task arm success delta peak steps agent_in agent_out compressor_in compressor_out restores retries retry_failed recovery_tokens recovery_units'.split()
data=[]
for tid in ids:
    ref=read(groups['h-ut'][tid])
    for a in arms:
        f=groups[a][tid]
        r=read(f)
        assert all(r['params'][k]==ref['params'][k] for k in ('id','split','guides','model','compression','smoke'))
        assert not r['params']['smoke']
        events=list(rows(f.parent/'recovery.jsonl'))
        assert sum(e['price'] for e in events)==r.get('recovery_units',0)<=BUDGET
        assert sum(e['tokens'] for e in events)==r.get('recovery_tokens',0)<=UNIT*BUDGET
        usage=list(rows(f.parent/'requests.jsonl'))
        row=dict(task=tid,arm=a,delta=int(r['success'])-int(ref['success']),
                 retry_failed=sum(e.get('retry_failed',False) for e in events))
        for k in ['success','peak','steps','restores','retries','recovery_tokens','recovery_units']:
            row[k]=int(r.get(k,0))
        for role in ['agent','compressor']:
            for short,full in [('in','input_tokens'),('out','output_tokens')]:
                row[role+'_'+short]=sum(x['usage'][full] for x in usage if x['role']==role)
        data.append(row)
dest=ROOT/'experiment-logs/ba-scores.csv'
with dest.open('w',encoding='utf-8-sig',newline='') as handle:
    w=csv.DictWriter(handle,fieldnames=fields)
    w.writeheader()
    w.writerows(data)
print('Paired completed tasks:',len(ids))
if ids:
    for a in arms:
        group=[r for r in data if r['arm']==a]
        print(a,'rescued',sum(r['delta']==1 for r in group),'regressed',sum(r['delta']==-1 for r in group),
              {k:round(mean(r[k] for r in group),4) for k in fields[2:]})
