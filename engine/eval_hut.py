"""Paired generation check on the private training split's held-out tasks."""
import json,os,sys,time,torch,random,math
from pathlib import Path
from collections import Counter
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel
import hashlib
root=Path('/kaggle/input')
data=json.loads(Path(sys.argv[1]).read_text())
key=data.pop('sha256')
assert key==hashlib.sha256(json.dumps(data,ensure_ascii=False,sort_keys=True).encode()).hexdigest()
metrics,=[p for p in root.rglob('acon_metrics.json') if json.loads(p.read_text())['data_sha256']==key]
m=json.loads(metrics.read_text())
assert not m['trial'] and m['updates']>0 and m['epochs']==3 and not set(m['valid_task_pool']) & set(m['train_task_pool'])
rows=[r for r in data['records'] if r['task_id'] in m['valid_task_pool']]
assert len(rows)==m['valid_n'] and len(rows)>0 and data['meta']['split']=='train'
device=int(sys.argv[2])
torch.cuda.set_device(device)
tok=AutoTokenizer.from_pretrained(m['model'],revision=m['model_revision'])
quant=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.float16)
base=AutoModelForCausalLM.from_pretrained(m['model'],revision=m['model_revision'],device_map={'':device},torch_dtype=torch.float16,quantization_config=quant,attn_implementation='sdpa')
model=PeftModel.from_pretrained(base,str(metrics.parent/'adapter')).eval()
from contextlib import nullcontext
@torch.inference_mode()
def predict(x,on):
    with (nullcontext() if on else model.disable_adapter()):
        generated=model.generate(input_ids=x,attention_mask=torch.ones_like(x),do_sample=False,max_new_tokens=1024,pad_token_id=tok.eos_token_id)[0,x.shape[1]:].tolist()
    return [i for i in generated if i not in tok.all_special_ids],len(generated)==1024
results=[]
for i,row in enumerate(rows):
    if i%int(sys.argv[3])!=device: continue
    ids=tok.apply_chat_template(row['messages'][:-1],tokenize=True,add_generation_prompt=True,enable_thinking=False)
    ref=tok.encode(row['messages'][-1]['content'],add_special_tokens=False)
    x=torch.tensor([ids if len(ids)<=1536 else ids[:512]+ids[-1024:]],device=model.device)
    pair=dict(index=i,reference=len(ref),input_length=x.shape[1])
    for on,name in enumerate(['base','hut']):
        gen,limit=predict(x,on)
        overlap=sum((Counter(gen)&Counter(ref)).values())
        pair[name]=dict(f1=2*overlap/(len(gen)+len(ref)),length=len(gen),limit=limit)
    results.append(pair)
    print('PAIR',pair,flush=True)
    Path(f'/kaggle/working/pairs{device}.json').write_text(json.dumps(results))
