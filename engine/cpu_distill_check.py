"""Small CPU sequence distillation check using real AppWorld teacher replies."""
import json,random,time,math
from pathlib import Path
from kaggle_qlora import read_data,loss
import torch
from transformers import Qwen3Config,Qwen3ForCausalLM
from tokenizers import Tokenizer,models,trainers,pre_tokenizers,decoders

def main():
    torch.set_num_threads(3)
    torch.manual_seed(42)
    root=Path(__file__).resolve().parent/'kaggle-transfer/pro2'
    out=root/'cpu-check'
    out.mkdir(exist_ok=True)
    m=next(x for x in json.loads((root/'manifest.json').read_text()) if
           (x['bench'],x['arm'],x['role'])==('appworld','h-ut','compressor'))
    packet,key=read_data(root/'upload'/m['file'])
    data=packet['records']
    ids=sorted(set(x['task_id'] for x in data))
    rng=random.Random(42)
    rng.shuffle(ids)
    val=set(ids[:max(1,len(ids)//5)])
    tk=Tokenizer(models.BPE())
    tk.pre_tokenizer=pre_tokenizers.ByteLevel(add_prefix_space=False)
    tk.decoder=decoders.ByteLevel()
    tk.train_from_iterator((msg['content'] for x in data if x['task_id'] not in val for msg in x['messages']),
         trainers.BpeTrainer(vocab_size=4096,special_tokens=['<eos>','<reply>'],initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),show_progress=False))
    tk.save(str(out/'tokenizer.json'))
    model=Qwen3ForCausalLM(Qwen3Config(vocab_size=tk.get_vocab_size(),hidden_size=64,head_dim=16,
        intermediate_size=160,num_hidden_layers=2,num_attention_heads=4,num_key_value_heads=2,
        max_position_embeddings=1024,tie_word_embeddings=True,bos_token_id=1,eos_token_id=0))
    train,valid=[],[]
    skipped=cropped=0
    for x in data:
        msgs=x['messages']
        target=tk.encode(msgs[-1]['content']).ids+[0]
        room=1023-len(target)
        if room<128:
            skipped+=1
            continue
        prompt=tk.encode('\n'.join(a['role']+': '+a['content'] for a in msgs[:-1])).ids
        if len(prompt)>room:
            cropped+=1
            prompt=prompt[:room//3]+prompt[-(room-room//3):]
        (valid if x['task_id'] in val else train).append((prompt+[1],target))
    assert train and valid
    @torch.no_grad()
    def evaluate():
        model.eval()
        return sum(loss(model,x).item() for x in valid)/len(valid)
    start=time.monotonic()
    opt=torch.optim.AdamW(model.parameters(),lr=0.002)
    scores=[evaluate()]
    print('initial',scores,flush=True)
    for epoch in range(3):
        rng.shuffle(train)
        model.train()
        for x in train:
            opt.zero_grad(set_to_none=True)
            l=loss(model,x)
            assert torch.isfinite(l)
            l.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
            opt.step()
        scores.append(evaluate())
        print(epoch+1,scores[-1],flush=True)
    model.save_pretrained(out)
    model=Qwen3ForCausalLM.from_pretrained(out,local_files_only=True)
    assert math.isclose(evaluate(),scores[-1],abs_tol=1e-4)
    stats=dict(student='random-init miniature Qwen3 CPU, full parameter, not 8B',parameters=model.num_parameters(),
         data_sha256=key,train_examples=len(train),validation_examples=len(valid),validation_task_pool=sorted(val),
         train_task_pool=sorted(set(ids)-val),skipped=skipped,cropped=cropped,validation_loss=scores,
         updates=len(train)*3,seconds=time.monotonic()-start,reload_verified=True)
    (out/'check.json').write_text(json.dumps(stats,indent=2),encoding='utf8')
    print('Saved',out,flush=True)

if __name__=='__main__':main()
