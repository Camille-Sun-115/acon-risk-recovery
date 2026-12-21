"""Read only local watcher files and Kaggle log streams."""
import json,re
from pathlib import Path
root=Path(__file__).resolve().parent/'kaggle-transfer/pro2'
read=lambda f:json.loads(f.read_text(encoding='utf8'))
def lines(folder):
    p=folder/'stream-v1.log'
    if not p.exists():return []
    b=p.read_bytes()
    return b.decode('utf-16' if b[:2]==b'\xff\xfe' else 'utf8',errors='replace').splitlines()
batch=root/'batch5'
ev=root/'hut-eval'
for d in [batch,ev]:
    if (d/'status.json').exists(): print(d.name,read(d/'status.json'))
groups=['AppWorld O-UT','AppWorld H-Prompt','AppWorld O-Prompt','OfficeBench H-UT','8QA H-UT']
state=['等待同卡前序任务']*5
resume=batch/'stream-resume.log'
for line in lines(batch)+(resume.read_text(encoding='utf8',errors='replace').splitlines() if resume.exists() else []):
    if m:=re.search(r'START (\d+) (\d+)',line):state[int(m[2])]='加载模型'
    if m:=re.search(r'\[(\d+)\] examples (\d+) (\d+)',line):state[int(m[1])]=f'训练 {m[2]}，验证 {m[3]}，准备首次更新'
    if m:=re.search(r'\[(\d+)\] epoch (\d+) step (\d+) / (\d+)',line):state[int(m[1])]=f'第 {m[2]} 轮，最近记录 {m[3]}/{m[4]}'
    if m:=re.search(r'EXIT (\d+) (\d+)',line):state[int(m[1])]='已完成，等待回收' if m[2]=='0' else '异常退出 '+m[2]
for i,name in enumerate(read(batch/'names.json')):
    if list((root/'return/five').glob(name[5:21]+'*/acon_metrics.json')):state[i]='已下载指标'
    print(groups[i],state[i])
pairs=set(re.findall(r"PAIR\s+\{'index': (\d+)",'\n'.join(lines(ev))))
print('留出生成对照，日志已记录',len(pairs),'pairs')
if (ev/'hut_paired.json').exists():
    result=read(ev/'hut_paired.json')
    print(result['base'],result['hut'])
