"""Validate policy decisions and publish paired statistics from completed tasks only."""
import csv,datetime,sys,time
from risk_ablation import BASE,DIR,ARMS,Ablation,VER,BUDGET,UNIT,read,fingerprint
from suite_config import rows
from risk_v2 import ARM

def summarize():
    root=BASE/'test'
    ref={f.parent.name:read(f) for f in (root/ARM).glob('*/result.json')}
    assert len(ref)==168
    data={ARM:ref}
    notes=['# AppWorld 风险感知恢复消融实验', '',datetime.datetime.now().strftime('本机更新时间 %Y-%m-%d %H:%M:%S'),'',
           '沿用原版 168 题。去重复动作组同时删除整段回答重复和 API 调用参数重复，保留重复观测。去错误组仅删除错误指示，候选内容过滤规则保持不变。两组均重新拟合并以训练事件得分第 75 百分位定阈值。随机组按训练集完整策略告警率 32.17% 触发，以种子 42、任务编号和事件序号确定抽样。所有组恢复上限均为每题 4 个 256 token 单位，实际消耗可不同。','',
           '|组别|完成|压缩事件|告警|恢复|恢复 token|','|---|---:|---:|---:|---:|---:|']
    for a in ARMS:
        model=read(DIR/(a+'.json'))
        data[a]={}
        alerts=0
        for f in sorted((root/a).glob('*/result.json')):
            t=f.parent.name
            r=read(f)
            expected=dict(ref[t]['params'],arm=a,controller=VER,policy_hash=fingerprint(model))
            assert r['params']==expected,f
            c=Ablation(f.parent,model)
            log=list(rows(f.parent/'recovery.jsonl'))
            assert len(log)==r['compressions']==r['decisions']
            for i,e in enumerate(log):
                c.index=i
                score,alert=c.decision(e['features'])
                assert (score,alert)==(e['risk'],e['alert']) and e['index']==i+1
                assert (e['action']=='restore')==bool(alert and e['candidates'])
                assert e['before']==c.balance and e['tokens']<=e['price']*UNIT
                c.balance-=e['price']
                alerts+=int(alert)
            assert 0<=c.balance<=BUDGET and r['recovery_units']==BUDGET-c.balance
            assert sum(e['tokens'] for e in log)==r['recovery_tokens']
            assert sum(e['action']=='restore' for e in log)==r['restores']
            data[a][t]=r
        def total(k):return sum(r[k] for r in data[a].values())
        notes.append(f"|{a}|{len(data[a])}/168|{total('decisions')}|{alerts}|{total('restores')}|{total('recovery_tokens')}|")
    n=sum(len(data[a]) for a in ARMS)
    paired=sorted(set.intersection(*(set(x) for x in data.values())))
    notes+=['',f'新增完成 {n}/504 条，四组共同完成 {len(paired)}/168 题。未完成不计失败。','',
            '## 四组共同完成的任务','', '过程数字只用于监控。胜负以各组相对完整策略的成功状态计算。题均输入仅统计智能体，未计压缩器。','',
            '|组别|成功数|胜|负|题均步数|题均输入|平均峰值|题均恢复 token|','|---|---:|---:|---:|---:|---:|---:|---:|']
    if paired:
        for a,d in data.items():
            delta=[int(d[t]['success'])-int(ref[t]['success']) for t in paired]
            avg=lambda k:sum(d[t][k] for t in paired)/len(paired)
            notes.append(f"|{a}|{sum(d[t]['success'] for t in paired)}|{delta.count(1)}|{delta.count(-1)}|{avg('steps'):.2f}|{avg('cost'):.2f}|{avg('peak'):.2f}|{avg('recovery_tokens'):.2f}|")
    notes+=['','## 与完整策略逐组配对','','各组按自己的已完成任务 ID 匹配原版。并行任务顺序交错，各组样本未对齐时不横向比较成功率。','',
            '|组别|配对数|完整策略成功|消融成功|胜|负|','|---|---:|---:|---:|---:|---:|']
    for a in ARMS:
        d=data[a]
        diff=[int(d[t]['success'])-int(ref[t]['success']) for t in d]
        notes.append(f"|{a}|{len(d)}|{sum(ref[t]['success'] for t in d)}|{sum(d[t]['success'] for t in d)}|{diff.count(1)}|{diff.count(-1)}|")
    file=DIR/'消融进度.md'
    tmp=file.with_suffix('.tmp')
    tmp.write_text('\n'.join(notes)+'\n',encoding='utf8')
    tmp.replace(file)
    if n==504:
        keys=['success','steps','cost','peak','restores','recovery_tokens','decisions']
        with (DIR/'paired.csv').open('w',encoding='utf-8-sig',newline='') as fp:
            w=csv.writer(fp)
            w.writerow(['id','arm']+keys)
            for t in paired:
                for a,d in data.items():w.writerow([t,a]+[d[t][k] for k in keys])
    print(datetime.datetime.now(),n,'/504',len(paired),'paired',flush=True)
    return n
if __name__=='__main__':
    for _ in range(2880 if '--watch' in sys.argv else 1):
        if summarize()==504 or '--watch' not in sys.argv:break
        time.sleep(60)
