"""Offline training and online scoring use the same prefix of agent events."""
import ast,math,re
from collections import Counter
from suite_config import ROOT,read,rows,save,split
from ba_control import fingerprint,Controller,PRIVATE,IDENT,packet,UNIT,BUDGET,tokens,append
from ba_audit import errors
from suite_runtime import PilotStopped

VERSION='risk-v2.0'
ARM='rba-pilot'
BASE=ROOT/'suite-runs/pro2/appworld'
FEATURES=['duplicate','error','repeat_api_args','repeat_observation','steps_log']
def calls(code):
    # Parse only. Do not execute any generated code, persist parameters or read task state.
    for part in re.findall(r'```(?:python|py)?\s*\n(.*?)```',code,re.S|re.I) or [code]:
        try:
            tree=ast.parse(part)
        except (SyntaxError,ValueError,RecursionError):
            continue
        for node in ast.walk(tree):
            if isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute):
                name=ast.unparse(node.func)
                if name.startswith('apis.'):
                    yield fingerprint(ast.dump(node)),name

def prefix(agent):
    answers=[x['answer'].strip() for x in agent]
    obs=[x['messages'][-1]['content'].strip() for x in agent if len(x['messages'])>2 and x['messages'][-1]['role']=='user']
    keys=[key for a in answers for key,_ in calls(a)]
    observations=[o for o in obs if len(o)>30]
    def dup(items):return int(len(items)>len(set(items)))
    return [dup(answers),int(any(errors.search(o) for o in obs)),dup(keys),dup(observations),math.log1p(len(agent))]

def events(d):
    prior=[]
    for x in rows(d/'trace.jsonl'):
        if x['role']=='agent':prior.append(x)
        elif x['role']=='compressor':yield prefix(prior)
def predict(model,x):
    z=model['bias']+sum(a*b for a,b in zip(model['weights'],x,strict=True))
    return 1/(1+math.exp(-max(-50,min(50,z))))

def train():
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score,average_precision_score
    import numpy as np
    train=split('appworld','train')
    test=split('appworld','test')
    assert not set(train)&set(test)
    X={}; Y={}; guide=set(); models=set()
    for t in train:
        d=BASE/'train/h-ut'/t
        r=read(d/'result.json');p=r['params']
        assert p['split']=='train' and p['arm']=='h-ut' and p['id']==t and not p['smoke']
        guide.add(fingerprint(p['guides']));models.add(p['model'])
        x=list(events(d))
        assert len(x)==r['compressions']
        if x:X[t]=x;Y[t]=int(not r['success'])
    assert len(guide)==len(models)==1
    def fit(ids):
        # Each task contributes unit weight even if it incurred multiple compressions.
        z=[(x,Y[t],1/len(X[t])) for t in ids for x in X[t]]
        xs,ys,sw=zip(*z)
        lr=LogisticRegression(max_iter=1000).fit(xs,ys,sample_weight=sw)
        m=dict(weights=lr.coef_[0].tolist(),bias=float(lr.intercept_[0]))
        scores=[predict(m,x) for x in xs]
        m['threshold']=float(np.quantile(scores,.75))
        return m
    families=sorted({t.split('_')[0] for t in X})
    cv=[]
    for fam in families:
        m=fit([t for t in X if t.split('_')[0]!=fam])
        for t in X:
            if t.split('_')[0]!=fam:continue
            high=max(predict(m,x) for x in X[t])
            cv.append((Y[t],high,int(high>=m['threshold'])))
    y,s,h=zip(*cv)
    metrics=dict(tasks=len(cv),families=len(families),failures=sum(y),alert=sum(h),caught=sum(a*b for a,b in zip(y,h)),
                 auc=float(roc_auc_score(y,s)),ap=float(average_precision_score(y,s)),prevalence=sum(y)/len(y))
    m=fit(list(X))
    m.update(version=VERSION,features=FEATURES,guide_hash=guide.pop(),model=models.pop(),cv=metrics,training_hash=fingerprint([X,Y]))
    # Select by baseline prefix scores only, never by outcome. Randomize the remainder by a fixed hash.
    scores={t:max((predict(m,x) for x in events(BASE/'test/h-ut'/t)),default=-1) for t in test}
    high=sorted(scores,key=lambda t:(-scores[t],fingerprint(t)))[:15]
    other=sorted(set(test)-set(high),key=lambda t:fingerprint(['risk-pilot-42',t]))[:15]
    m.update(high=high,other=other,pilot=[t for pair in zip(high,other) for t in pair])
    dest=BASE/'risk-v2/policy.json'
    if dest.exists() and read(dest)!=m:raise ValueError('Frozen pilot changed')
    save(dest,m)
    print(metrics,m['threshold'],m['weights'],flush=True)
    print('pilot',len(m['pilot']),len(set(m['pilot'])),flush=True)



def words(text):
    return set(re.findall('[a-z]{4,}',text.lower()))-set('that this from have with then your print true false apis return name task user list data code'.split())

class RiskController(Controller):
    def __init__(self,out,model):
        super().__init__(out,ARM)
        self.model=model
    def decision(self,x):
        score=predict(self.model,x)
        return score,score>=self.model['threshold']
    def apply(self,summary,raw,task):
        agent=[x for x in rows(self.out/'trace.jsonl') if x['role']=='agent']
        x=prefix(agent)
        score,alert=self.decision(x)
        query=words(str(task)+' '+' '.join(m['answer'] for m in agent[-2:]))
        for m in raw[2:]:
            if m['role']!='user':continue
            text=m['content'].strip()
            if len(text)<25 or PRIVATE.search(text) or errors.search(text):continue
            key=fingerprint(text)
            if not any(k==key for k,_ in self.archive):self.archive.append((key,text))
        candidates=[]
        for j,(key,text) in enumerate(self.archive):
            if key in self.used or text in summary:continue
            gap=next((m for m in IDENT.finditer(text) if not re.search(r'(?<!\d)'+m[1]+r'(?!\d)',summary)),None)
            start=max(0,gap.start()-110) if gap else 0
            piece=packet(text[start:start+2000])
            price=math.ceil(tokens(piece)/UNIT)
            relevance=len((words(piece.split('\n',2)[-1]) & query)-words(summary))
            if price<=self.balance and (relevance>=1 or (gap and query & words(text[start:start+500]))):
                candidates.append(((int(bool(gap))+min(4,relevance))/price,j,key,piece,price))
        action='continue';piece='';key=None;price=0
        if alert and candidates:
            _,_,key,piece,price=max(candidates)
            self.used.add(key)
            action='restore'
        self.index+=1
        size=tokens(piece)
        if price>self.balance or size>price*UNIT:raise PilotStopped('Risk recovery budget exceeded')
        append(self.out/'recovery.jsonl',dict(index=self.index,features=x,risk=score,alert=alert,
            candidates=len(candidates),action=action,bookmark=key,before=self.balance,price=price,tokens=size))
        self.counts[action]+=1
        self.balance-=price
        self.extra+=size
        return summary+piece

def schedule(g,items):
    from plan_b import MAIN,THRESHOLD_ARMS,interleave,Optimizer
    from suite_dual import batch
    root=g.base/'appworld'
    policy=read(root/'risk-v2/policy.json')
    ids=policy['pilot']
    opt=Optimizer(g,'appworld')
    guide=opt.guides('h-ut')
    if (len(ids)!=30 or len(set(ids))!=30 or not set(ids)<=set(items)
        or policy['version']!=VERSION or policy['model']!=g.args.model
        or fingerprint(guide)!=policy['guide_hash']):raise PilotStopped('Invalid frozen pilot')
    def jobs(a,subset):
        rule=guide if a in (ARM,'ba-fixed') else opt.guides(a)
        result=[]
        for t in subset:
            f=root/'test'/a/t/'result.json'
            if f.exists():
                p=read(f)['params']
                if p['smoke'] or p['arm']!=a or p['guides']!=rule or p['model']!=g.args.model or p['id']!=t or p['split']!='test':
                    raise PilotStopped('Stored parameters differ '+str(f))
                if a==ARM and p['policy_hash']!=fingerprint(policy):raise PilotStopped('Pilot policy mismatch')
            else:result.append(('appworld','test',items[t],a,a,rule))
        return result
    if g.args.stage=='riskfull':
        from suite_config import compression
        if len(items)!=168 or set(items)!=set(split('appworld','test')):
            raise PilotStopped('Official test split mismatch')
        first=jobs(ARM,ids)
        if first:batch(g,first)
        if jobs(ARM,ids):raise PilotStopped('Original 30 pilot records required')
        for t in items:
            f=root/'test'/ARM/t/'result.json'
            if f.exists() and read(f)['params']['compression']!=compression('appworld',ARM,g.args.model,False):
                raise PilotStopped('Risk compression mismatch')
        remaining=sorted(set(items)-set(ids),key=lambda t:fingerprint(['risk-full-42',t]))
        pending=jobs(ARM,remaining)
        print('RiskFull: 30 pilot results reused, additional tasks pending',len(pending),flush=True)
        batch(g,pending)
        batch(g,jobs('ba-fixed',items))
    else:
        print('Risk V2 pilot first. Frozen sample of 30. V1 adaptive and blind retired.',flush=True)
        batch(g,jobs(ARM,ids))
        batch(g,jobs('ba-fixed',ids))
    other=[j for a in MAIN+THRESHOLD_ARMS for j in jobs(a,items)]
    batch(g,other if g.args.stage=='riskfull' else interleave(other,jobs('ba-fixed',[t for t in items if t not in ids])))

if __name__=='__main__':train()
