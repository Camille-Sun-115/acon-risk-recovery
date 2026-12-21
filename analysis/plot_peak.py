"""Generate a data-only SVG of the paired peak differences."""
import csv
from pathlib import Path
root=Path(__file__).resolve().parent
with (root/'pilot.csv').open(encoding='utf-8-sig') as f:
    values={(r['task'],r['arm']):int(r['peak']) for r in csv.DictReader(f)}
ds=sorted([(v-values[t,'h-ut'],t) for (t,a),v in values.items() if a=='rba-pilot'],reverse=True)
assert len(ds)==30
out=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1080 475" width="1080" height="475" role="img">',
     '<title>第二版相对 UT 的逐题峰值差</title>',
     '<rect width="1080" height="475" rx="16" fill="#f5f8fa"/>',
     '<g font-family="Microsoft YaHei, PingFang SC, Noto Sans CJK SC, sans-serif">']
def label(x,y,text,size=18,fill='#163452',weight=400,anchor='start'):
    out.append(f'<text x="{x}" y="{y}" fill="{fill}" font-size="{size}" text-anchor="{anchor}" font-weight="{weight}">{text}</text>')
def line(x,y,X,Y,color):
    out.append(f'<path d="M{x} {y} L{X} {Y}" stroke="{color}" stroke-width="1.2"/>')
label(36,46,'30 道任务的峰值输入变化',26,weight=700)
label(36,79,'第二版减去原始 UT，按差值从大到小排列，每根柱对应一道题。',17)
label(795,46,'增加',18,'#ac4828',700)
label(888,46,'减少',18,'#007872',700)
zero=366
for k in (-20,0,20,40,60,80):
    y=zero-k*2.85
    line(100,y,1020,y,'#7f96a5' if k==0 else '#d7e1e6')
    label(86,y+6,str(k),16,anchor='end')
label(34,112,'千 token',15)
for i,(diff,t) in enumerate(ds):
    x=111+i*30
    size=abs(diff)*.00285
    y=zero-size if diff>=0 else zero
    fill='#bf5431' if diff>0 else '#00817b'
    out.append(f'<rect x="{x}" y="{y}" width="20" height="{size}" fill="{fill}"><title>{t}  {diff:+,}</title></rect>')
label(156,124,f'{ds[0][1]}   +{ds[0][0]:,} token',19,'#a83e21',700)
line(133,zero-ds[0][0]*.00285,151,118,'#bf5431')
label(421,196,f'全组净变化    {sum(d for d,_ in ds):+,} token',20,weight=700)
label(421,232,f'其余 29 题合计    {sum(d for d,_ in ds[1:]):+,} token',19)
label(36,455,'数据来自 AppWorld 配对实验。峰值为每题单次智能体输入的最大值，排除系统提示。',16)
out.append('</g></svg>')
(root/'peak.svg').write_text('\n'.join(out),encoding='utf8')
