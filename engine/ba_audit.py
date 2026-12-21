"""Offline paired diagnostics for experiment 1. Never used by policy fitting."""
from pathlib import Path
import csv, re, json
from collections import Counter
from suite_config import ROOT, rows, read, split

base=ROOT/'suite-runs/pro2/appworld/test'
out=ROOT/'experiment-logs'
errors=re.compile(r'Traceback \(most recent call last\)|\b(?:Key|Name|Type|Syntax|Value|Index|Attribute|Assertion|Permission|Runtime)Error:|^Exception:|^Error:',re.M)
ids=re.compile(r'''["']([\w]*_id|id)["']\s*:\s*["']?([0-9]{1,18})\b''',re.I)
def inspect(folder):
    r=read(folder/'result.json')
    t=list(rows(folder/'trace.jsonl'))
    a=[e for e in t if e['role']=='agent']
    assert r['params']['split']=='test' and not r['params']['smoke'] and len(a)==r['steps']
    code=[e['answer'].strip() for e in a]
    count=Counter(code)
    obs=[e['messages'][-1]['content'] for e in a if len(e['messages'])>2 and e['messages'][-1]['role']=='user']
    missing=0
    for e in t:
        if e['role']!='compressor': continue
        history=e['messages'][-1]['content'].partition('## [HISTORY OF INTERACTIONS]')[2].partition('## PRIORITIZE')[0]
        summary=e['answer'].split('# History Summary',1)[-1]
        missing+=sum(not re.search(r'(?<!\d)'+n+r'(?!\d)',summary) for n in set(v for _,v in ids.findall(history)))
    return dict(ok=int(r['success']),steps=len(a),cap=int(len(a)>=50),compressions=r['compressions'],
                duplicates=len(code)-len(count),error_obs=sum(bool(errors.search(o)) for o in obs),
                omitted_numbers=missing,peak=r['peak'])
def run():
    pairs=[]
    for task in split('appworld','test'):
        row={'task':task}
        for arm,label in [('full','full'),('h-ut','ut')]:
            r=inspect(base/arm/task)
            row.update({label+'_'+k:v for k,v in r.items()})
        pairs.append(row)
    assert len(pairs)==168
    with (out/'ba-pairs.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=pairs[0])
        w.writeheader()
        w.writerows(pairs)
    c=Counter((p['full_ok'],p['ut_ok']) for p in pairs)
    bad=[p for p in pairs if not p['ut_ok']]
    good=[p for p in pairs if p['ut_ok']]
    lines=['# 实验一 · AppWorld 历史压缩失败轨迹分析','',
           f'同一批 168 道官方测试题，完整历史与 UT 都成功 {c[1,1]} 题，都失败 {c[0,0]} 题。仅完整历史成功 {c[1,0]} 题，仅 UT 成功 {c[0,1]} 题。每种设置每题只有一次已完成运行，不能分离模型随机性和压缩的因果效应。',
           '', '## 轨迹信号','', '|UT 分组|题数|触发压缩|有重复回复|出现错误文本|有编号未原样保留|达到 50 步|','|---|---:|---:|---:|---:|---:|---:|']
    for label,group in [('失败',bad),('成功',good)]:
        lines.append('|'+label+'|'+str(len(group))+'|'+'|'.join(str(sum(p['ut_'+k]>0 for p in group)) for k in ('compressions','duplicates','error_obs','omitted_numbers','cap'))+'|')
    lines+=['','## UT 未通过任务','', '|任务|完整历史|步数|压缩次数|重复回复|错误文本次数|未原样保留编号数|','|---|---|---:|---:|---:|---:|---:|']
    for p in bad:
        lines.append(f"|{p['task']}|{'通过' if p['full_ok'] else '未通过'}|{p['ut_steps']}|{p['ut_compressions']}|{p['ut_duplicates']}|{p['ut_error_obs']}|{p['ut_omitted_numbers']}|")
    lines+=['','## 解释与限制','','重复回复按同题内去除首尾空白后完全相同的模型输出计数，未必代表同一环境状态。错误文本仅统计后续智能体请求所见的最近工具观测中常见异常字符串，可能漏报或误报。编号只检查每次压缩历史中形如 id 或 *_id 的整数字段值在摘要中是否仍可见，同次去重、跨次相加。未保留的编号也可能与目标无关。三个信号允许重叠，均不等同于失败原因。',
    '', '优先复核仅完整历史成功的案例，并分别统计新增方法挽救和退化的任务。实验二不读取本表、测试反馈或这些任务的答案。测试结果此前已做过探索性分析，若需要全新盲测，应另选从未查看的数据。']
    (out/'实验一_失败轨迹分析.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    print('\n'.join(lines[:24]))
if __name__=='__main__':run()
