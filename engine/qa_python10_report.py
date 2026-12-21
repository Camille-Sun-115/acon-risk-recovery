"""Summarize the fixed 10-question protocol experiment without invoking models."""
from suite_config import ROOT, read, rows, MODEL
from statistics import mean,median
from collections import Counter
import csv,json
BASE=ROOT/'experiment-logs/qa-python10'
MAIN=ROOT/'suite-runs/pro2'

def stats(root,tag,ids):
    out={}
    attempts=Counter()
    archived={}
    if tag=='JSON':
        for t in ids:
            for p in (MAIN/'interrupted').glob('8qa-'+t+'-*'):
                # Each restart moves the partial trajectory before reserving a new request.
                archived[t]=max(archived.get(t,0),int(p.name.rsplit('-',1)[1])/1e9)
    for a in rows(root/'attempts.jsonl'):
        key=a["path"].replace(chr(92),'/')
        tid=key.split('/')[-1]
        if key.startswith("8qa/test/full/") and a['time']>=archived.get(tid,0):
            attempts[tid]+=1
    for tid in ids:
        p=root/'8qa/test/full'/tid
        if not (p/'result.json').exists():continue
        r=read(p/'result.json')
        params=r['params']
        assert params['id']==tid and params['arm']=='full' and params['model']==MODEL and not params['smoke']
        assert params['action_protocol']=='wiki18-'+tag.lower()+'-v1'
        history=read(p/'env_history.json')
        tr=list(rows(p/'trace.jsonl'))
        sent=list(rows(p/'requests.jsonl'))
        assert len(tr)==r['steps']==len(history) and attempts[tid]>=len(tr)
        bad=r['invalid'] if tag=='Python' else sum(x['info']['reason']=='invalid_action' for x in history)
        success=sum('Retrieved documents:' in x['observation'] for x in history)
        assert success==r['searches']
        out[tid]=dict(task=tid,protocol=tag,submitted=int(r['stop']=='final_answer' and len(r['detail'])==8),
                      EM=r['score'],F1=r['f1'],steps=r['steps'],peak=r['peak'],searches=success,
                      invalid=bad,requests=attempts[tid],extra_attempts=attempts[tid]-len(tr),
                      input_tokens=sum(x['usage']['input_tokens'] for x in sent),
                      output_tokens=sum(x['usage']['output_tokens'] for x in sent))
    return out

def main():
    ids=read(BASE/'ids.json')
    assert len(set(ids))==len(ids)==10
    a,b=stats(MAIN/"interrupted/qa-json-v1",'JSON',ids),stats(BASE,'Python',ids)
    print('Scored:',len(a),len(b))
    if not a.keys()==b.keys()==set(ids):return
    with (BASE/'paired.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(a[ids[0]]))
        w.writeheader()
        for i in ids:
            for group in (a,b):w.writerow(group[i])
    lines=['# 8QA 检索调用方式小规模验证','',
      '在官方 8QA 测试集按原始顺序取前 10 条任务，每条包含 8 个问题。复用 JSON 组已有正式成绩，Python 组单独运行。两组均使用 gpt-6.1-terra、Full 完整历史、Wiki-18 BM25、每轮一次查询和最多 30 步。每题的 EM 与 F1 为 8 项答案的平均分，再对 10 题等权平均。','',
      'Python 组要求模型输出代码块，检查调用形式与字面量后交给原 Smolagents 本地 Python 执行器。允许检索、打印检索结果和提交答案。JSON 组由本地程序解析结构化指令。两组均允许下一轮纠正格式错误。Python 组修改了提示词并限制了动作范围，不能视作原论文任意 Python 代码执行方式的严格复刻。','',
      '|指标|JSON|Python|','|---|---:|---:|']
    for name,k in [('完成八项提交的任务','submitted'),('平均 EM','EM'),('平均 F1','F1'),('平均步数','steps'),('平均峰值输入（非系统 token）','peak'),('成功检索次数','searches'),('格式错误步数','invalid'),('请求尝试数','requests'),('超出轨迹步数的请求','extra_attempts'),('实际输入 token 合计','input_tokens'),('实际输出 token 合计','output_tokens')]:
        def val(g):
            values=[x[k] for x in g.values()]
            if k in ('steps','peak','EM','F1'):return f'{mean(values):.4f}'
            return str(sum(values))
        lines.append(f'|{name}|{val(a)}|{val(b)}|')
    lines+=['','峰值按单题中单步最大非系统输入计算，再对 10 题平均。实际用量来自已返回 usage 的请求。请求尝试包含重试，不含早期旧协议中断的两次请求。','']
    for g in [a,b]:
        s=sum(x['searches'] for x in g.values())
        n=sum(x['steps']-x['submitted'] for x in g.values())
        lines.append(f"{next(iter(g.values()))['protocol']} 组除最终提交外，共 {n} 步，其中 {s} 步成功返回检索结果，比例 {s/n:.2%}。")
    lines+=['','|任务尾号|JSON EM|Python EM|JSON F1|Python F1|JSON 步数|Python 步数|','|---|---:|---:|---:|---:|---:|---:|']
    for tid in ids:
        x,y=a[tid],b[tid]
        lines.append(f"|{tid.split('_')[-1]}|{x['EM']:.3f}|{y['EM']:.3f}|{x['F1']:.3f}|{y['F1']:.3f}|{x['steps']}|{y['steps']}|")
    lines+=['']
    for k in ['EM','F1']:
        d=[b[i][k]-a[i][k] for i in ids]
        lines.append(f"按任务比较 {k}，Python 组较高 {sum(x>0 for x in d)} 题，持平 {d.count(0)} 题，较低 {sum(x<0 for x in d)} 题，平均差 {mean(d):+.4f}。")
    lines+=['','这是 10 对单次运行，提示词、运行时段与动作接口同时变化，无法分离各自影响。样本来自测试集，仅作工程诊断，不用于选择正式评分协议或优化指南。正式实验已统一切换至 Python，复用这 10 条 Python Full 轨迹。原 JSON 记录归档供对照。','', '[逐题统计](paired.csv)']
    (BASE/'8QA调用方式对照.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    print('\n'.join(lines[6:20]+lines[-6:-3]))
if __name__=='__main__':main()
