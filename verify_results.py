"""Offline validation of the submitted snapshot. Standard library only."""
import csv,json,math,statistics as st
from pathlib import Path
from collections import defaultdict
R=Path(__file__).resolve().parent
def require(ok,what):
    if not ok:raise ValueError(what)
def rows(s):
    with (R/s).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def get(s):return json.loads((R/s).read_text(encoding='utf-8-sig'))
def avg(d,k):return st.mean(float(r[k]) for r in d.values())
def ok(r):return int(float(r['score']))
def paired(b,d):
    require(b.keys()==d.keys(),'mismatched IDs')
    v=[ok(b[t])-ok(d[t]) for t in d]
    w,l=v.count(1),v.count(-1)
    p=min(1,2*sum(math.comb(w+l,k) for k in range(min(w,l)+1))/2**(w+l))
    print(f'  risk wins {w}, losses {l}, exact two-sided p={p:.6f}')
    return (w,l)
data=defaultdict(lambda:defaultdict(dict))
tasks=rows('results/tasks.csv')
require(len(tasks)==4121,'row count')
for r in tasks:
    d=data[r['bench']][r['arm']]
    require(r['id'] not in d,'duplicate')
    d[r['id']]=r
for r in rows('results/scores.csv'):
    a=r['arm']
    if a in ['ba-adaptive','ba-blind']:continue
    d=data[r['dataset']][a]
    require(len(d)==int(r['n']),a)
    for k in ('score','steps','peak','f1'):
        if r[k]:require(abs(avg(d,k)-float(r[k]))<.0000051,(a,k))
for b,count,n in [('appworld',20,168),('officebench',4,82),('8qa',4,100)]:
    groups=data[b]
    shared=set.intersection(*(set(d) for d in groups.values()))
    require(len(groups)==count and len(shared)==n,b)
    print(b,'shared',n)
    for a,d in sorted(groups.items()):
        x={i:d[i] for i in shared}
        print(f'{a:17}  n={len(d)}  paired_score={avg(x,"score"):.6f}  peak={avg(x,"peak"):.2f}')
aw=data['appworld']
B=aw['rba-pilot']
for arm,wins in [('h-ut',(4,4)),('ba-fixed',(6,3)),('rba-no-action',(9,3)),('rba-no-error',(6,1)),('rba-random',(5,1))]:
    print(arm)
    require(paired(B,aw[arm])==wins,arm)
for file,keys in [('analysis/paired168.csv',('task','ok')),('results/paired.csv',('id','success'))]:
    seen=set()
    for r in rows(file):
        a,t=r['arm'],r[keys[0]]
        require((a,t) not in seen,'pair duplication')
        seen.add((a,t))
        z=aw[a][t]
        require(ok(z)==int(r[keys[1]] in ('True','1')),t)
        for k in ['steps','peak','recovery_tokens','restores']:
            require(int(r[k])==int(z[k] or 0),(t,k))
    require(len(seen)==(504 if file.startswith('analysis') else 672),file)
require(sum(int(r['recovery_tokens']) for r in B.values())==43011,'budget')
require(sum(ok(B[t])!=ok(aw['h-ut'][t]) and int(B[t]['restores'])==0 for t in B)==5,'flip audit')
kg=rows('results/kaggle_scores.csv')
require(len(kg)==6 and sum(int(r['train_n'])+int(r['valid_n']) for r in kg)==1008,'distill samples')
for r in kg:
    m=get('results/distill/'+r['bench']+'-'+r['arm']+'.json')
    require(not m['trial'] and m['updates']>0 and m['data_sha256']==r['data_sha256'],'training tag')
    require(not set(m['train_task_pool'])&set(m['valid_task_pool']),'leakage')
    for key in ['loss_before','loss_after','train_n','valid_n','truncated','skipped']:
        require(float(r[key])==m[key],key)
    require(m['loss_after']<m['loss_before'],'loss')
g=get('results/hut_paired.json')
require(sorted(p['index'] for p in g['pairs'])==list(range(24)),'pair index')
for name in ('base','hut'):
    for k in ['f1','limit','length']:
        require(math.isclose(st.mean(row[name][k] for row in g['pairs']),g[name][k]),k)
print('PASS 4121 scored trajectories, six adapters, 24 paired generations.')

