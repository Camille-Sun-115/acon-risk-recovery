"""Summarize saved AppWorld test traces. No remote requests."""
import csv,json,statistics
from collections import Counter
from suite_config import ROOT,read,rows
out=ROOT/'kaggle-transfer/pro2/hut-eval'
test=ROOT/'suite-runs/pro2/appworld/test'
stats=[]
for f in sorted((test/'h-ut').glob('*/result.json')):
    r=read(f)
    t=f.parent.name
    full=read(test/'full'/t/'result.json')
    for x,arm in [(r,'h-ut'),(full,'full')]:
        p=x['params']
        assert (p['bench'],p['arm'],p['id'],p['split'],p['student'],p['smoke'])==('appworld',arm,t,'test',None,False)
    assert r['params']['model']==full['params']['model']
    d=Counter()
    for req in rows(f.parent/'requests.jsonl'):
        role=req['role']
        assert role in ('agent','compressor')
        d[role]+=1
        d[role+'_tokens']+=req['usage']['total_tokens']
    stats.append(dict(task=t,full=int(full['success']),hut=int(r['success']),steps=r['steps'],peak=r['peak'],calls=d['compressor'],compressor_tokens=d['compressor_tokens'],agent_tokens=d['agent_tokens']))
assert len(stats)==168
with (out/'teacher168.csv').open('w',newline='',encoding='utf-8-sig') as fp:
    w=csv.DictWriter(fp,fieldnames=list(stats[0]))
    w.writeheader()
    w.writerows(stats)
total=lambda key:sum(x[key] for x in stats)
n=sum(x['calls']>0 for x in stats)
c=total('compressor_tokens')
a=total('agent_tokens')
gain=sum(x['hut']>x['full'] for x in stats)
loss=sum(x['hut']<x['full'] for x in stats)
s=f"""# AppWorld 历史 UT 下游对照基线

同一批 168 道 test_normal 任务，完整历史成功 {total('full')} 题（{total('full')/168:.2%}），教师历史 UT 成功 {total('hut')} 题（{total('hut')/168:.2%}）。从完整历史切换到教师历史 UT 后，{gain} 题由失败转为成功，{loss} 题由成功转为失败。

教师历史 UT 的请求日志中，{n} 题出现压缩器请求，另外 {168-n} 题没有压缩器请求。共记录 {total('calls')} 次压缩器请求，使用 {c:,} 个 token。智能体使用 {a:,} 个 token。压缩器占两类请求总 token 的 {c/(a+c):.2%}。统计使用 usage.total_tokens，包含缓存输入，不能直接换算为费用节省。

后续端到端测试应固定指南、任务、智能体及触发阈值，替换压缩器，在全体 168 题上配对统计成功率，同时单列教师触发过压缩的固定子集。新轨迹可能改变触发次数和智能体用量。当前表仅包含教师结果。

[逐题记录](teacher168.csv)
"""
(out/'教师基线.md').write_text(s,encoding='utf8')
print(s[:260])
