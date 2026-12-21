"""Frozen AppWorld feature ablations, trained only on H-UT train prefixes."""
from risk_v2 import BASE, FEATURES, VERSION, RiskController, fingerprint, events, predict
from suite_config import read,save,split,compression
from ba_control import BUDGET,UNIT

ARMS={'rba-no-action':['duplicate','repeat_api_args'],'rba-no-error':['error'],'rba-random':FEATURES}
DIR=BASE/'risk-ablation'
VER='risk-ablation-v1'

def freeze():
    from sklearn.linear_model import LogisticRegression
    import numpy as np
    ref=read(BASE/'risk-v2/policy.json')
    assert ref['features']==FEATURES and ref['version']==VERSION
    train=split('appworld','train')
    assert len(train)==90 and not set(train)&set(split('appworld','test'))
    X,Y={},{}
    for t in train:
        f=BASE/'train/h-ut'/t
        r=read(f/'result.json')
        p=r['params']
        assert (p['split'],p['arm'],p['id'],p['model'],p['smoke'])==('train','h-ut',t,ref['model'],False)
        assert fingerprint(p['guides'])==ref['guide_hash']
        xs=list(events(f))
        assert len(xs)==r['compressions']
        if xs:X[t]=xs;Y[t]=int(not r['success'])
    assert fingerprint([X,Y])==ref['training_hash']
    xs,ys,w=zip(*[(x,Y[t],1/len(X[t])) for t in X for x in X[t]])
    def fit(drop):
        keep=[j for j,k in enumerate(FEATURES) if k not in drop]
        lr=LogisticRegression(max_iter=1000).fit(np.asarray(xs)[:,keep],ys,sample_weight=w)
        weights=[0.]*len(FEATURES)
        for j,v in zip(keep,lr.coef_[0]): weights[j]=float(v)
        m=dict(weights=weights,bias=float(lr.intercept_[0]))
        m['threshold']=float(np.quantile([predict(m,x) for x in xs],.75))
        return m
    for k,v in fit([]).items():np.testing.assert_allclose(v,ref[k],rtol=1e-7,atol=1e-9)
    prob=sum(predict(ref,x)>=ref['threshold'] for x in xs)/len(xs)
    for arm,drop in ARMS.items():
        m=fit(drop) if arm!='rba-random' else dict(probability=prob,seed=42)
        m.update(arm=arm,version=VER,reference=fingerprint(ref),model=ref['model'],guide_hash=ref['guide_hash'],
                 features=FEATURES,removed=drop,budget=BUDGET,unit=UNIT,training_hash=ref['training_hash'])
        dest=DIR/(arm+'.json')
        if dest.exists() and read(dest)!=m:raise ValueError('Frozen policy changed')
        save(dest,m)
        print(arm,m.get('weights'),m.get('threshold',prob),flush=True)
    print(len(X),'tasks',len(xs),'training events. Full policy reproduced.')

class Ablation(RiskController):
    def __init__(self,out,model):
        super().__init__(out,model)
        self.arm=model['arm']
    def decision(self,x):
        if self.arm!='rba-random':return super().decision(x)
        p=self.model['probability']
        u=int(fingerprint([self.model['seed'],self.out.name,self.index+1])[:13],16)/2**52
        return p,u<p

def policy(arm,guide,model):
    m=read(DIR/(arm+'.json'))
    ref=read(BASE/'risk-v2/policy.json')
    if (m['arm']!=arm or m['version']!=VER or m['removed']!=ARMS[arm] or m['reference']!=fingerprint(ref)
        or m['model']!=model or m['guide_hash']!=fingerprint(guide) or (m['budget'],m['unit'])!=(BUDGET,UNIT)):
        raise ValueError('Ablation policy mismatch')
    return m

def schedule(g,items):
    from suite_dual import batch
    assert g.base/'appworld'==BASE and len(items)==168 and set(items)==set(split('appworld','test'))
    guide=read(BASE/'test/rba-pilot'/min(items)/'result.json')['params']['guides']
    arms=list(ARMS)
    hashes={a:fingerprint(policy(a,guide,g.args.model)) for a in arms}
    ref=read(BASE/'risk-v2/policy.json')
    ids=sorted(items,key=lambda t:fingerprint(['ablate-42',t]))
    jobs=[]
    for t in ids:
        orig=read(BASE/'test/rba-pilot'/t/'result.json')['params']
        assert orig['policy_hash']==fingerprint(ref) and orig['guides']==guide and orig['id']==t and not orig['smoke']
        assert orig['compression']==compression('appworld','rba-pilot',g.args.model)
    for i in range(len(ids)):
        for j,a in enumerate(arms):
            t=ids[(i+56*j)%len(ids)]
            f=BASE/'test'/a/t/'result.json'
            if f.exists():
                expected=read(BASE/'test/rba-pilot'/t/'result.json')['params']
                expected.update(arm=a,controller=VER,policy_hash=hashes[a])
                if read(f)['params']!=expected:raise ValueError('Stored result mismatch '+str(f))
            else:jobs.append(('appworld','test',items[t],a,a,guide))
    print('Ablation pending',len(jobs),'of 504',flush=True)
    batch(g,jobs)

if __name__=='__main__':freeze()
