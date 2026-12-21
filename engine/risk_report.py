"""Read completed pilot trajectories and write an aggregate report, no inference."""
from suite_config import ROOT,rows,read
from risk_v2 import ARM,BASE,VERSION,fingerprint,events,predict
from statistics import mean,median
from datetime import datetime
import math,csv,time,sys

log=ROOT/'experiment-logs'
names={'h-ut':'ACON UT',ARM:'风险恢复 V2','ba-fixed':'固定恢复'}

def sample(t,a,p):
    d=BASE/'test'/a/t
    if not (d/'result.json').exists():return
    r=read(d/'result.json')
    q=r['params']
    assert q['id']==t and q['arm']==a and q['split']=='test' and not q['smoke']
    assert q['model']==p['model'] and fingerprint(q['guides'])==p['guide_hash']
    u=list(rows(d/'requests.jsonl'))
    e=list(rows(d/'recovery.jsonl'))
    if a==ARM:
        assert q['controller']==VERSION and q['policy_hash']==fingerprint(p)
        assert len(e)==r['compressions']==r['decisions']
        budget=4
        for v,x in zip(e,events(d),strict=True):
            assert v['before']==budget and x==v['features'] and abs(predict(p,x)-v['risk'])<1e-8
            assert v['alert']==(v['risk']>=p['threshold'])
            assert (v['action']=='restore')==bool(v['alert'] and v['candidates'])
            assert 0<=v['tokens']<=v['price']*256
            budget-=v['price']
        assert budget>=0 and sum(x['tokens'] for x in e)==r['recovery_tokens']<=1024
    rr=dict(task=t,stratum='high' if t in p['high'] else 'other',arm=a,ok=int(r['success']),steps=r['steps'],peak=r['peak'],
        compressions=r['compressions'],alerts=sum(v.get('alert',False) for v in e),
        restores=r.get('restores',0),recovery_tokens=r.get('recovery_tokens',0),calls=len(u))
    for role in ('agent','compressor'):
        for part in ('input','output'):
            rr[role+'_'+part]=sum(row['usage'][part+'_tokens'] for row in u if row['role']==role)
    for part in ('input','output'):
        rr[part]=rr['agent_'+part]+rr['compressor_'+part]
    return rr

def report():
    p=read(BASE/'risk-v2/policy.json')
    ids=p['pilot']
    assert len(set(ids))==len(ids)==30
    groups={a:{t:s for t in ids if (s:=sample(t,a,p))} for a in names}
    ref,v2,fixed=groups.values()
    assert len(ref)==30
    out=log/'risk-v2-paired.csv'
    with out.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(ref[ids[0]]))
        w.writeheader()
        for t in ids:
            for a in names:
                if t in groups[a]:w.writerow(groups[a][t])
    cv=p['cv']
    lines=['# AppWorld 风险感知恢复 · 30 题试跑', '',
        f"更新于 {datetime.now():%Y-%m-%d %H:%M:%S}。V2 已完成 {len(v2)}/30，固定规则对照已覆盖 {len(fixed)}/30。未完成任务不纳入比较。",
        '', '## 训练与抽样','',
        f"90 条历史 UT 训练轨迹中有 {cv['tasks']} 条触发压缩，按 {cv['families']} 个任务族逐族留出。逐任务取最高风险，ROC AUC 为 {cv['auc']:.3f}，平均精确率为 {cv['ap']:.3f}，失败占比为 {cv['prevalence']:.3f}。预警 {cv['alert']} 题，命中 {cv['caught']}/{cv['failures']} 道失败题。",
        '',f"逻辑回归输入包括回复重复、错误文本、相同 API 调用表达式重复、长观测重复和已执行步数的对数。重复观测用于近似进展停滞。仅使用压缩发生前的模型调用记录。每道题训练总权重为 1。风险分数未校准，阈值为训练决策分数的第 75 百分位（{p['threshold']:.4f}）。错误文本由正则识别，API 表达式按语法树比较，变量实值可能不同。",
        '',"达到阈值且有与任务或最近回复词汇相关的可用片段时，按缺失编号、摘要未覆盖的词与成本排序补回。每题 4 个单位，每单位 256 token，最多补回 1024 token。已逐条复算 V2 的特征、决策与预算。未触发压缩的任务仍计入测试。",
        '',"在 168 条 UT 测试轨迹中按最高风险取前 15 题，余下按固定哈希取 15 题。名单在实测前冻结，抽样不读取成败标签。设计参考过本测试集的诊断结果，且高风险组按同一次 UT 运行的信号选取，随机波动和回归均值可能带来表面改善。结果只适用于此次探索，不能外推为全量效果。"]
    def section(title,tasks,arms):
        if not tasks:return
        lines.extend(['','## '+title,'','|方法|成功/题数|平均步数|平均峰值|题均总输入|题均总输出|题均请求|恢复题数|补回总量|',
                      '|---|---:|---:|---:|---:|---:|---:|---:|---:|'])
        for a in arms:
            rs=[groups[a][t] for t in tasks]
            vals='|'.join(f"{mean(r[k] for r in rs):.1f}" for k in ('steps','peak','input','output','calls'))
            lines.append(f"|{names[a]}|{sum(r['ok'] for r in rs)}/{len(rs)}|{vals}|{sum(r['restores']>0 for r in rs)}|{sum(r['recovery_tokens'] for r in rs)}|")
        for a in arms:
            if a==ARM:continue
            win=[t for t in tasks if v2[t]['ok']>groups[a][t]['ok']]
            loss=[t for t in tasks if v2[t]['ok']<groups[a][t]['ok']]
            diff=[v2[t]['input']-groups[a][t]['input'] for t in tasks]
            lines.extend(['',f"与 {names[a]} 相比，V2 挽回 {len(win)} 题，回退 {len(loss)} 题。逐题输入量差值中位数为 {median(diff):+.0f} token。"])
    common=[t for t in ids if t in v2]
    section('与原始 UT 配对',common,['h-ut',ARM])
    if v2:
        lines+=['',f"共 {sum(x['compressions'] for x in v2.values())} 次决策，{sum(x['alerts'] for x in v2.values())} 次预警，执行恢复 {sum(x['restores'] for x in v2.values())} 次。"]
    if common:
        lines+=['','### 动作与结果变化','','|V2 是否执行恢复|题数|UT 失败转成功|UT 成功转失败|双方失败|双方成功|','|---|---:|---:|---:|---:|---:|']
        for acted in (True,False):
            ts=[t for t in common if bool(v2[t]['restores'])==acted]
            hist=[(ref[t]['ok'],v2[t]['ok']) for t in ts]
            lines.append(f"|{'有' if acted else '无'}|{len(ts)}|{hist.count((0,1))}|{hist.count((1,0))}|{hist.count((0,0))}|{hist.count((1,1))}|")
        lines+=['','未执行恢复时，两次运行仍可能因模型随机性而出现差异。按动作分组属于事后描述，不能用组间均值估计恢复的因果效应。']
    section('高风险组',[t for t in common if t in p['high']],['h-ut',ARM])
    section('其余抽样组',[t for t in common if t in p['other']],['h-ut',ARM])
    section('三组均已完成的题目',[t for t in common if t in fixed],list(names))
    if len(common)==len(fixed)==30:
        def total(a,key):return sum(row[key] for row in groups[a].values())
        lines[3:3]=['','## 试跑结论','',
            f"原始 UT、第二版、固定规则分别成功 {total('h-ut','ok')}、{total(ARM,'ok')}、{total('ba-fixed','ok')} 题。第二版执行 {total(ARM,'restores')} 次恢复，固定规则执行 {total('ba-fixed','restores')} 次。相对固定规则，第二版补回的文本量减少 {1-total(ARM,'recovery_tokens')/max(1,total('ba-fixed','recovery_tokens')):.1%}，这是补回量的变化，不等于总推理费用下降。",'']
    if len(common)==30:
        import numpy as np
        fam=sorted({t.split('_')[0] for t in common})
        agg=[]
        metrics=['ok','steps','input','output','peak','calls']
        for key in fam:
            cohort=[t for t in common if t.split('_')[0]==key]
            agg.append([len(cohort)]+[sum(v2[t][k]-ref[t][k] for t in cohort) for k in metrics])
        draws=np.random.default_rng(42).integers(0,len(fam),(10000,len(fam)))
        resampled=np.asarray(agg)[draws].sum(axis=1)
        low,high=np.quantile(resampled[:,1:]/resampled[:,:1],[.025,.975],axis=0)
        lines+=['','## 同题差值的不确定性','',
            f'按 {len(fam)} 个任务族有放回抽样 10000 次，保留同一族内的配对题，随机种子为 42。给出 V2 减 UT 的均值差和百分位区间。区间仅反映这批题按族重抽样时的波动，未覆盖模型重复运行的不确定性，也不能消除选题偏差。',
            '','|指标|均值差|逐题差值中位数|探索性 95% 区间|','|---|---:|---:|---:|']
        for i,(k,label) in enumerate(zip(metrics,['成功率（百分点）','步数','输入量','输出量','峰值','请求数'])):
            scale=100 if k=='ok' else 1
            ds=[(v2[t][k]-ref[t][k])*scale for t in common]
            lines.append(f'|{label}|{mean(ds):+.2f}|{median(ds):.2f}|[{low[i]*scale:.2f}, {high[i]*scale:.2f}]|')
    lines+=['','## 逐题核对' ,'','输入输出量包含完成轨迹的智能体与压缩器，单位为 token。峰值是单次智能体输入的本地估计。中断或重试的额外开销另计。成功记 1，失败记 0。','',
        '|任务|分组|UT|V2|固定|预警次数|恢复次数|补回量|总输入差值 V2 减 UT|','|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for t in common:
        z=v2[t]
        lines.append(f"|{t}|{'高风险' if t in p['high'] else '其余'}|{ref[t]['ok']}|{z['ok']}|{fixed.get(t,{}).get('ok','—')}|{z['alerts']}|{z['restores']}|{z['recovery_tokens']}|{z['input']-ref[t]['input']:+}|")
    lines+=['','[下载逐题用量明细](risk-v2-paired.csv)']
    (log/'第二版小规模验证.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    print(datetime.now(),len(v2),len(fixed),sum(x['restores'] for x in v2.values()),flush=True)
    return len(v2)==len(fixed)==30

if __name__=='__main__':
    while not report() and '--watch' in sys.argv:time.sleep(90)
