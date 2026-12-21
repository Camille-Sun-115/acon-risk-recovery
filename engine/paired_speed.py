"""Recompute matched AppWorld runtime and exact repeated assistant replies offline."""
import json
import csv
from pathlib import Path

root = Path(__file__).resolve().parent
base = root / 'suite-runs/pro2/appworld/test'
out = root / 'experiment-logs'
arms = ['full', 'fifo', 'retrieval']
paths = {k: {p.parent.name: p for p in (base/k).glob('*/result.json')} for k in arms}
ids = sorted(set.intersection(*(set(v) for v in paths.values())))
if not ids:
    raise SystemExit('No paired tasks')
lines = ['# AppWorld 配对耗时分析', '',
         f'仅使用三个方法均已完成的 {len(ids)} 道题。按任务编号排序。时间来自每题 elapsed，包含环境、检索和模型调用，不包含进程停机间隔。首题完整历史耗时由日志时间差估算。',
         '', '|样本|方法|通过|秒/题|步/题|秒/步|满 50 步|满步耗时占比|满步且重复至少 10 次|',
         '|---|---|---:|---:|---:|---:|---:|---:|---:|']
with (out/'paired_speed.csv').open('w',encoding='utf-8-sig',newline='') as fp:
    writer = csv.writer(fp)
    writer.writerow(['arm','task','success','seconds','steps','duplicate_replies'])
    for arm in arms:
        rows = []
        for tid in ids:
            f = paths[arm][tid]
            r = json.loads(f.read_text(encoding='utf8'))
            with f.with_name('trace.jsonl').open(encoding='utf8') as stream:
                replies = [x['answer'].strip() for x in map(json.loads,stream) if x['role']=='agent']
            assert len(replies) == r['steps']
            r['dup'] = len(replies)-len(set(replies))
            writer.writerow([arm,tid,r['success'],r['elapsed'],r['steps'],r['dup']])
            rows.append(r)
        for label, group in [('全部',rows),('前30',rows[:30]),('末30',rows[-30:])]:
            n = len(group)
            t = sum(x['elapsed'] for x in group)
            steps = sum(x['steps'] for x in group)
            capped = [x for x in group if x['steps']==50]
            share = sum(x['elapsed'] for x in capped)/t
            rep = sum(x['dup']>=10 for x in capped)
            ok = sum(x['success'] for x in group)
            lines.append(f'|{label}|{arm}|{ok}/{n}|{t/n:.2f}|{steps/n:.2f}|{t/steps:.2f}|{len(capped)}|{share:.1%}|{rep}|')
lines.extend(['','重复数为去除首尾空白后智能体回复总数减去不同回复数。完全相同的文本可能对应不同环境状态，不能单凭重复次数认定任务陷入死循环。秒/步按总耗时除以总步数计算。'])
(out/'配对耗时分析.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
