"""Draw all 168 paired peak changes, one column per task."""
from pathlib import Path
import csv
root=Path(__file__).resolve().parent
with (root/'paired168.csv').open(encoding='utf-8-sig') as f:
    values={(r['task'],r['arm']):int(r['peak']) for r in csv.DictReader(f)}
ds=sorted([(v-values[t,'h-ut'],t) for (t,a),v in values.items() if a=='rba-pilot'],reverse=True)
assert len(ds)==168
svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="560" viewBox="0 0 1120 560">','<title>全部 168 题峰值变化</title>',
    '<rect width="1120" height="560" rx="14" fill="#f3f7fa"/>',
    '<g font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif" fill="#173551">']
def label(x,y,s,size=18,anchor='start',color='#173551'):
    svg.append(f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" fill="{color}">{s}</text>')
label(40,46,'第二版的峰值开销集中在少数长任务',27)
label(40,79,'每根柱代表一题，按第二版减去原始 UT 的峰值输入差从大到小排列。',18)
label(880,53,'峰值增加',19,color='#af461d')
label(997,53,'峰值降低',19,color='#007569')
zero=325
for v in [-60,-30,0,30,60,90]:
    y=zero-2.25*v
    color='#98a9b6' if not v else '#d8e2e8'
    svg.append(f'<path d="M92 {y}H1070" stroke="{color}"/>')
    label(78,y+6,str(v),16,'end')
label(21,102,'千 token',15)
for i,(v,t) in enumerate(ds):
    x=100+5.7*i
    h=abs(v)*.00225
    y=zero-h if v>=0 else zero
    color='#b74820' if v>0 else '#027b73'
    svg.append(f'<rect x="{x:.2f}" y="{y:.3f}" width="4.8" height="{h:.3f}" fill="{color}"><title>{t} {v:+,}</title></rect>')
label(129,151,f'{ds[0][1]}   {ds[0][0]:+,}',18,color='#a83e21')
label(129,171,f'{ds[1][1]}   {ds[1][0]:+,}',18,color='#a83e21')
label(1029,482,f'{ds[-1][1]}   {ds[-1][0]:+,}',18,'end','#007569')
label(533,222,f'前两题合计增加 {sum(v for v,_ in ds[:2]):,} token',22)
label(533,257,f'占全部 168 题净增量的 {sum(v for v,_ in ds[:2])/sum(v for v,_ in ds):.1%}',18)
label(40,529,'峰值按每题单次智能体输入最大值统计，排除系统提示。净增量是所有带符号差值之和。',16)
svg.append('</g></svg>')
(root/'peak168.svg').write_text(chr(10).join(svg),encoding='utf8')
