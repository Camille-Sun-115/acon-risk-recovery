"""Recompute trial/extension/combined estimates from public numerical exports."""
from collections import Counter
from pathlib import Path
from statistics import mean,median
import csv,json,math
import numpy as np

ROOT=Path(__file__).resolve().parent
A='h-ut'; B='rba-pilot'; C='ba-fixed'
NAMES={A:'ACON UT',B:'风险感知恢复',C:'固定规则恢复'}
METRICS=('ok','steps','input','output','peak','calls')
def data():
    p=json.loads((ROOT/'policy.json').read_text(encoding='utf8'))
    with (ROOT/'paired168.csv').open(encoding='utf-8-sig') as f:records=list(csv.DictReader(f))
    d={a:{} for a in NAMES}
    for row in records:
        t=row['task'];a=row['arm']
        assert t not in d[a] and row['cohort']==('pilot' if t in p['pilot'] else 'extension')
        d[a][t]={k:int(v) for k,v in row.items() if k not in ('task','arm','stratum','cohort')}
    assert len(d[A])==168 and set(p['pilot'])<=d[B].keys()<=d[A].keys() and d[C].keys()<=d[A].keys()
    with (ROOT/'pilot.csv').open(encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            assert all(int(row[k])==v for k,v in d[row['arm']][row['task']].items())
    logs=Counter(); balances={t:4 for t in d[B]}
    with (ROOT/'actions168.csv').open(encoding='utf-8-sig') as f:
        for e in csv.DictReader(f):
            t=e['task']
            z=p['bias']+sum(float(e[k])*w for k,w in zip(p['features'],p['weights']))
            score=1/(1+math.exp(-z))
            assert abs(score-float(e['risk']))<1e-7
            alert=score>=p['threshold']
            assert alert==(e['alert']=='True')
            acted=e['action']=='restore'
            assert acted==(alert and int(e['candidates'])>0)
            assert int(e['before'])==balances[t] and int(e['index'])==logs[t,'compressions']+1
            size=int(e['tokens']);price=int(e['price'])
            assert price==math.ceil(size/256) and (size>0)==acted
            balances[t]-=price
            assert balances[t]>=0
            for k,v in [('compressions',1),('alerts',int(alert)),('restores',int(acted)),('recovery_tokens',size)]:
                logs[t,k]+=v
    for t in d[B]:
        for k in ['compressions','alerts','restores','recovery_tokens']:assert logs[t,k]==d[B][t][k]
    return d,p

def paired(d,ids,ref):
    group=sorted({t.split('_')[0] for t in ids})
    def diff(t,k):return d[B][t][k]-d[ref][t][k]
    mat=[]
    for fam in group:
        ts=[t for t in ids if t.split('_')[0]==fam]
        mat.append([len(ts)]+[sum(diff(t,k) for t in ts) for k in METRICS])
    sample=np.random.default_rng(42).integers(0,len(mat),(10000,len(mat)))
    z=np.asarray(mat)[sample].sum(axis=1)
    low,high=np.quantile(z[:,1:]/z[:,:1],[.025,.975],axis=0)
    pairs=Counter((d[ref][t]['ok'],d[B][t]['ok']) for t in ids)
    k1,k2=pairs[0,1],pairs[1,0]
    res={}
    for i,key in enumerate(METRICS):
        scale=100 if key=='ok' else 1
        v=[scale*diff(t,key) for t in ids]
        res[key]=(mean(v),median(v),scale*low[i],scale*high[i])
    return k1,k2,res

def table(d,ids,arms):
    lines=['|方案|成功题数|成功率|题均步数|题均请求|平均峰值|题均总输入|题均总输出|恢复次数|补回量|',
           '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for a in arms:
        def total(k):return sum(d[a][t][k] for t in ids)
        n=len(ids)
        av=[total(k)/n for k in ('steps','calls','peak','input','output')]
        lines.append(f"|{NAMES[a]}|{total('ok')}/{n}|{total('ok')/n:.2%}|"+'|'.join(f'{v:,.2f}' for v in av)+f"|{total('restores')}|{total('recovery_tokens'):,}|")
    return lines

def render(d,p):
    ids=sorted(d[B]); pilot=set(p['pilot']); ext=sorted(set(ids)-pilot)
    aligned=sorted(set(ids)&d[C].keys())
    lines=[f"第二版已完成 **{len(ids)}/168** 题，其中复用原 30 题，补跑 {len(ext)}/138 题。固定规则已与第二版对齐 {len(aligned)} 题。"]
    if len(ids)<168:lines+=['','扩测仍在进行。当前汇总只包含已完成的共同任务，不能据此推断全量成绩。']
    lines+=['','模型、特征、筛选阈值与每题 1024 token 的补回上限在扩测前冻结。30 题包含按既有风险选出的 15 题，追加部分为同一测试集的全部剩余题，不是来自独立新环境的外部验证。旧目录名 rba-pilot 沿用至全量阶段，以任务编号和冻结策略哈希核对复用记录。', '']
    for label,cohort,arms in [('全部已完成的同题对照',ids,[A,B] if len(aligned)<len(ids) else [A,B,C]),('仅补跑任务',ext,[A,B]),('原试跑任务',sorted(pilot),[A,B,C])]:
        if not cohort:continue
        lines+=['**'+label+'**','']+table(d,cohort,arms)
        wins,losses,stats=paired(d,cohort,A)
        acted=[t for t in cohort if d[B][t]['restores']]
        w=sum(d[B][t]['ok']>d[A][t]['ok'] for t in acted)
        l=sum(d[B][t]['ok']<d[A][t]['ok'] for t in acted)
        lines+=['',f'相对 UT，{wins} 题从失败转为成功，{losses} 题从成功转为失败。第二版在 {len(acted)} 题实际补回片段，其中转为成功 {w} 题、转为失败 {l} 题。','']
        if cohort==ids:
            lines+=['|第二版减 UT|均值差|差值中位数|按任务族重抽样的 95% 区间|','|---|---:|---:|---:|']
            for key,k in zip(METRICS,['成功率（百分点）','步数','输入量','输出量','峰值','请求次数']):
                a,b,c,e=stats[key];lines.append(f'|{k}|{a:+.2f}|{b:.2f}|[{c:.2f}, {e:.2f}]|')
            lines+=['',f"按 {len(set(t.split('_')[0] for t in ids))} 个任务族重抽样 10,000 次。区间仅描述任务族抽样波动，未覆盖模型多次运行的方差。平均峰值按题统计单次智能体非系统输入最大值，输入、输出与补回量以 token 计。",'']
    if aligned:
        if len(aligned)<len(ids):lines+=['**固定规则已完成的共同子集**','']+table(d,aligned,[A,B,C])+['']
        w,l,detail=paired(d,aligned,C)
        lines+=[f"在与固定规则对齐的 {len(aligned)} 题上，第二版较固定规则有 {w} 题转为成功、{l} 题转为失败。成功率差的任务族重抽样区间为 [{detail['ok'][2]:.2f}, {detail['ok'][3]:.2f}] 个百分点。两组同时改变了触发条件和片段排序，不能单独估计风险模型的因果收益。",'']
    return '\n'.join(lines)
if __name__=='__main__':
    print(render(*data()))
