"""Plan B: shared budget, two task lanes, deterministic paired evaluation."""
from itertools import zip_longest
from suite_config import MAIN, ABLATE, ROOT, split, read, save
from suite_dual import batch
from suite_opt import Optimizer
from ba_control import ARMS, VERSION, fit, fingerprint
from responses_adapter import PilotStopped

THRESHOLD_ARMS=['h-ut-2048','h-ut-8192','o-ut-512','o-ut-2048']
CORE=['full','h-prompt','h-ut','h-co']
def arms(b):
    return MAIN+THRESHOLD_ARMS+list(ARMS) if b=='appworld' else CORE
def interleave(left,right):
    return [x for pair in zip_longest(left,right) for x in pair if x is not None]

def execute(g,items):
    root=g.base/'appworld'
    opt=Optimizer(g,'appworld')
    guide=opt.guides('h-ut')
    train=split('appworld','train')
    if set(train)&set(items):raise PilotStopped("Split overlap")
    def jobs(arm):
        rule=opt.guides(arm) if arm not in ARMS else guide
        return [('appworld','test',task,arm,arm,rule) for task in items.values()]
    def done(job):
        _,kind,item,arm,folder,rules=job
        f=root/kind/folder/item['id']/'result.json'
        if not f.exists(): return False
        p=read(f)['params']
        if p['arm']!=arm or p['id']!=item['id'] or p['guides']!=rules or p['model']!=g.args.model or p['split']!=kind or p['smoke']:
            raise PilotStopped('Stored parameters differ: '+str(f))
        return True
    def pending(group):
        return [j for j in group if not done(j)]
    for a in MAIN:
        group=pending(jobs(a))
        if group:batch(g,group)
    exploration=pending([('appworld','train',task,'ba-explore','ba-explore',guide) for task in train.values()])
    thresholds=pending([j for a in THRESHOLD_ARMS for j in jobs(a)])
    n=len(exploration)
    print('Plan B: interleaved ACON and BA-ACON',len(thresholds),n,flush=True)
    # Begin by checking one recovery task against one ACON task. Never schedule a task twice.
    if n:
        batch(g,interleave(exploration[:1],thresholds[:1]))
        batch(g,interleave(exploration[1:],thresholds[1:n]))
    model=fit(root,guide)
    print('Frozen controller',fingerprint(model),model['action_counts'],flush=True)
    # Optional clean-run handoff before the discontinued V1 online comparisons.
    import os
    if os.environ.get('ACON_PREPARE_ONLY')=='1':
        batch(g,thresholds[n:])
        return
    tests=[]
    for arm in ARMS:
        tests.append(jobs(arm))
    # Interleave methods across the same paired cohort; all completed records revalidate on resume.
    batch(g,interleave(thresholds[n:],[j for group in zip(*tests) for j in group]))
