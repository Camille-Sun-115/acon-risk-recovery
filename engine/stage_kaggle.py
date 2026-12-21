"""Build a single private, de-identified AppWorld training job. No network calls."""
import json, re, hashlib, shutil
from kaggle_pack import ROOT, digest, clean, read, save
from kaggle_qlora import read_data

base=ROOT/'kaggle-transfer/pro2'
def scrub(s):
    s=clean(re.sub(r'eyJ[\w-]{10,}\.[\w.=-]*','[redacted]',s))
    def alias(m):
        return 'contact_'+hashlib.sha256(m.group().encode()).hexdigest()[:10]
    s=re.sub(r'[\w.+-]+@[\w.-]+\.[a-zA-Z]{2,}',alias,s)
    s=re.sub(r'(?<!\w)(?:\+?\d[ .()-]*){10,16}(?!\w)',alias,s)
    s=re.sub(r'(?i)(?:[a-z]:[\\/]+users[\\/]+)[^\\/\s]+','[local_user]',s)
    s=re.sub(r'(?i)(\b(?:password|access_token|api_key|refresh_token|secret)\b[\x22\x27\x60]*\s*(?:[:=]|is\b)\s*[\x22\x27\x60]*)([\w./+~-]{5,})',r'\1[redacted]',s)
    if re.search(r'eyJ[\w-]{10,}\.|\bKGAT_|\bsk-[\w-]{16,}|[\w.-]+@[\w.-]+\.[a-zA-Z]{2,}',s):
        raise ValueError('Unexpected identifying string')
    return s

if __name__=='__main__':
    selected=next(x for x in read(base/'manifest.json') if (x['bench'],x['arm'],x['role'])==('appworld','h-ut','compressor'))
    body,key=read_data(base/'upload'/selected['file'])
    assert key==selected['sha256'] and body['meta']['split']=='train'
    for record in body['records']:
        for m in record['messages']:
            m['content']=scrub(m['content'])
    body['meta']['redaction']='contact-v1'
    tag=digest(body)
    name='acon_'+tag[:16]+'.json'
    dest=base/'private-job'
    save(dest/'data'/name,dict(**body,sha256=tag))
    assert read_data(dest/'data'/name)[1]==tag
    nb=read(ROOT/'ACON_Kaggle_T4.ipynb')
    for cell in nb['cells']:
        src=''.join(cell['source'])
        if cell['cell_type']=='markdown' and src.startswith('# ACON'):
            src='# ACON AppWorld H-UT · Qwen3-8B QLoRA\nPrivate formal compressor training, seed 42.'
        if cell['cell_type']=='code':
            src=src.replace('TRIAL = True','TRIAL = False').replace('DATA_NAME = ""','DATA_NAME = "'+name+'"')
            if "script.write_text" in src:
                src="script = Path('/kaggle/working/acon_train.py')\nscript.write_text("+repr((ROOT/'kaggle_qlora.py').read_text(encoding='utf8'))+",encoding='utf8')"
            compile(src,'notebook','exec')
        cell['source']=src.splitlines(keepends=True)
    save(dest/'kernel'/'train.ipynb',nb)
    import os
    if os.environ.get("KAGGLE_USERNAME"):
        u=os.environ["KAGGLE_USERNAME"]+"/"
        ds=u+'acon-appworld-ut-private-'+tag[:8]
        save(dest/'data/dataset-metadata.json',dict(id=ds,title='ACON AppWorld UT Private '+tag[:8],isPrivate=True,licenses=[dict(name='other')]))
        meta=dict(id=u+'acon-hut-qwen3-8b-'+tag[:8],title='ACON HUT Qwen3 8B '+tag[:8],code_file='train.ipynb',language='python',kernel_type='notebook',is_private=True,enable_gpu=True,enable_internet=True,dataset_sources=[ds],competition_sources=[],kernel_sources=[],machine_shape='NvidiaTeslaT4',docker_image_pinning_type='latest')
        save(dest/'kernel/kernel-metadata.json',meta)
    print(name,len(body['records']),tag)
