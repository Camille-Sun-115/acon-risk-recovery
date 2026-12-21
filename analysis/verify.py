"""Offline refit, grouped validation, feature ablations and paired evaluation."""
from pathlib import Path
from collections import defaultdict, Counter
import csv, json, hashlib, math
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score

ROOT=Path(__file__).resolve().parent
def load(name):
    with (ROOT/name).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))
def sha(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
def family(t):
    return t.split('_')[0]
def check(ok):
    if not ok:raise ValueError('Evidence cross-check failed')
p=json.loads((ROOT/'policy.json').read_text(encoding='utf8'))
keys=p['features']
def vector(r):
    return [int(r[k]) for k in keys[:-1]]+[float(r[keys[-1]])]
tr=defaultdict(list);te=defaultdict(list);y={}
for r in load('features.csv'):
    t=r['task']
    part=tr if r['split']=='train' else te
    xs=part[t]
    if part is te:check(r['failed']=='')
    if int(r['event']):
        xs.append(vector(r))
        if part is tr:y[t]=int(r['failed'])
check(len(tr)==90 and len(te)==168 and not tr.keys()&te.keys())
X={t:xs for t,xs in tr.items() if xs}
check(sha([X,y])==p['training_hash'])

def fit(ids,idx):
    rows=[(np.array(x)[idx],y[t],1/len(X[t])) for t in ids for x in X[t]]
    a,b,w=zip(*rows)
    model=LogisticRegression(max_iter=1000).fit(a,b,sample_weight=w)
    threshold=np.quantile(model.predict_proba(a)[:,1],.75)
    return model,threshold
def score(m,x,idx):
    z=m.intercept_[0]+sum(a*b for a,b in zip(m.coef_[0],np.array(x)[idx]))
    return 1/(1+math.exp(-z))
def validate(idx):
    out=[]
    for f in sorted(set(map(family,X))):
        model,threshold=fit([t for t in X if family(t)!=f],idx)
        for t in X:
            if family(t)==f:
                s=max(score(model,x,idx) for x in X[t])
                out.append((y[t],s,int(s>=threshold-1e-12)))
    actual,scores,hits=zip(*out)
    return [roc_auc_score(actual,scores),average_precision_score(actual,scores),
            sum(hits),sum(a*h for a,h in zip(actual,hits))]
allcols=list(range(5))
model,tau=fit(list(X),allcols)
np.testing.assert_allclose(model.coef_[0],p['weights'],atol=1e-7)
np.testing.assert_allclose([model.intercept_[0],tau],[p['bias'],p['threshold']],atol=1e-7)
print('V2 grouped validation: model | AUC | AP | alerted | caught')
for name,idx in [('V2',allcols),('steps only',[4]),('no steps',[0,1,2,3])]+[('without '+keys[k],[j for j in allcols if j!=k]) for k in range(4)]:
    auc,ap,n,c=validate(idx)
    print(name,round(auc,5),round(ap,5),n,c)
    if name=='V2':
        np.testing.assert_allclose([auc,ap,n,c],[p['cv'][k] for k in ['auc','ap','alert','caught']])
scores={t:max((score(model,x,allcols) for x in te[t]),default=-1) for t in te}
high=sorted(te,key=lambda t:(-scores[t],sha(t)))[:15]
other=sorted(set(te)-set(high),key=lambda t:sha(['risk-pilot-42',t]))[:15]
check(p['high']==high and p['other']==other and p['pilot']==[t for pair in zip(high,other) for t in pair])
pilot=load('pilot.csv')
A='h-ut';B='rba-pilot';C='ba-fixed'
ids=p['pilot']
D={(r['task'],r['arm']):r for r in pilot}
check(len(D)==len(pilot)==90 and set(D)=={(t,a) for t in ids for a in (A,B,C)})
def val(t,a,key):return int(D[t,a][key])
budgets=defaultdict(lambda:4);log=defaultdict(Counter)
for r in load('decisions.csv'):
    t=r['task'];sc=score(model,vector(r),allcols)
    check(t in ids and abs(sc-float(r['risk']))<1e-6)
    check((sc>=tau-1e-12)==(r['alert']=='True'))
    act=r['action']=='restore'
    check(act==(r['alert']=='True' and int(r['candidates'])>0))
    check(budgets[t]==int(r['before']) and int(r['index'])==log[t]['compressions']+1)
    size=int(r['tokens']);price=int(r['price'])
    check(math.ceil(size/256)==price and act==(size>0))
    budgets[t]-=price
    check(budgets[t]>=0)
    log[t].update(compressions=1,alerts=int(r['alert']=='True'),restores=int(act),recovery_tokens=size)
for t in ids:
    for k in ['compressions','alerts','restores','recovery_tokens']:check(log[t][k]==val(t,B,k))
for a in [A,B,C]:
    print(a,'success/steps/peak/input/output/calls/restores/tokens')
    print([sum(val(t,a,k) for t in ids) / (1 if k in ['ok','restores','recovery_tokens'] else len(ids))
           for k in ['ok','steps','peak','input','output','calls','restores','recovery_tokens']])
    if a!=B:print('paired (other,V2)',Counter((val(t,a,'ok'),val(t,B,'ok')) for t in ids))
families=sorted(set(map(family,ids)))
metrics=['ok','steps','input','output','peak','calls']
agg=[]
for f in families:
    group=[t for t in ids if family(t)==f]
    agg.append([len(group)]+[sum(val(t,B,k)-val(t,A,k) for t in group) for k in metrics])
draws=np.random.default_rng(42).integers(0,len(agg),(10000,len(agg)))
samples=np.asarray(agg)[draws].sum(axis=1)
print('Paired V2 - UT, 95% cluster bootstrap interval; success in fractions',metrics)
print(np.quantile(samples[:,1:]/samples[:,:1],[.025,.975],axis=0))
base=defaultdict(dict)
for r in load('appworld.csv'):
    a=r['arm'];t=r['task'];check(t not in base[a]);base[a][t]=r
for a,results in base.items():
    check(results.keys()==te.keys())
    print(a,sum(int(r['ok']) for r in results.values()),*[round(np.mean([int(r[k]) for r in results.values()]),3) for k in ['steps','peak']])
for t in ids:
    for k in ('steps','ok','peak'):check(int(base[A][t][k])==val(t,A,k))
eligible=sorted(t for t in te if te[t])
labels=[1-int(base[A][t]['ok']) for t in eligible]
risk=[scores[t] for t in eligible]
flags=Counter((a,b>=p['threshold']) for a,b in zip(labels,risk))
print('Test UT diagnostics (not used in fitting)',len(eligible),roc_auc_score(labels,risk),
      average_precision_score(labels,risk),flags)
check(flags==Counter({(0,False):66,(0,True):64,(1,True):7,(1,False):4}))
print('All cross-checks passed.')
