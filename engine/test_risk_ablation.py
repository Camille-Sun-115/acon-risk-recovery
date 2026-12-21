import unittest
from types import SimpleNamespace
from unittest.mock import patch
from risk_ablation import *

class Check(unittest.TestCase):
    def test_decision(self):
        for a,drop in ARMS.items():
            m=read(DIR/(a+'.json'))
            c=Ablation(BASE/'test'/a/'example',m)
            x=[0,0,0,0,1.]
            y=[int(k in drop) for k in FEATURES]
            y[-1]=1.
            self.assertEqual(c.decision(x),c.decision(y))
            if a=='rba-random':
                self.assertTrue(0<m['probability']<1)
                self.assertEqual(c.decision(x),Ablation(c.out,m).decision(y))
            else:
                for k in drop:self.assertEqual(m['weights'][FEATURES.index(k)],0)
    def test_queue(self):
        args=SimpleNamespace(model='gpt-6.1-terra',stage='riskablate',candidates=5,cost_weight=.1)
        g=SimpleNamespace(base=BASE.parent,args=args,smoke=False)
        items=split('appworld','test')
        with patch('suite_dual.batch') as mock:
            schedule(g,items)
            jobs=mock.call_args.args[1]
        keys={(job[3],job[2]['id']) for job in jobs}
        self.assertEqual(len(jobs),len(keys))
        self.assertEqual(keys,{(a,t) for a in ARMS for t in items if not (BASE/'test'/a/t/'result.json').exists()})
        for a in ARMS:
            self.assertEqual(compression('appworld',a,args.model),compression('appworld','rba-pilot',args.model))
if __name__=='__main__':unittest.main()
