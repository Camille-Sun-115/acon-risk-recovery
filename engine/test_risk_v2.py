import unittest,tempfile
from pathlib import Path
from suite_config import append,rows
from risk_v2 import RiskController,prefix,events,ARM
from suite import select_arms
from types import SimpleNamespace
class TestRisk(unittest.TestCase):
    def test_prefix(self):
        step=dict(role='agent',answer='print(apis.x.y(a=2))',messages=[{},{},dict(role='user',content='ValueError: missing field with many characters')])
        with tempfile.TemporaryDirectory(dir='.tmp') as d:
            f=Path(d)/'trace.jsonl'
            for x in (step,dict(role='compressor'),step):append(f,x)
            self.assertEqual(list(events(Path(d))),[prefix([step])])
            self.assertEqual(prefix([step,step])[:4],[1,1,1,1])
    def test_decision(self):
        with tempfile.TemporaryDirectory(dir='.tmp') as d:
            c=RiskController(Path(d),dict(weights=[0]*5,bias=2,threshold=.5))
            for i in range(10):
                c.apply('summary',[{},{},dict(role='user',content='{"id":'+str(i)+'} orders '+'y '*700)],'find orders')
            self.assertLessEqual(c.extra,1024)
            self.assertEqual(c.balance,0)
            self.assertEqual(c.counts['restore'],2)
    def test_skip(self):
        with tempfile.TemporaryDirectory(dir='.tmp') as d:
            c=RiskController(Path(d),dict(weights=[0]*5,bias=-2,threshold=.5))
            self.assertEqual(c.apply('summary',[{},{},dict(role='user',content='{"id":67} orders '+'y '*700)],'find orders'),'summary')
    def test_queue(self):
        arms=select_arms(SimpleNamespace(stage='riskpilot'),'appworld')
        self.assertTrue({ARM,'ba-fixed','o-ut-512','o-ut-2048'}<=set(arms))
        self.assertFalse({'ba-blind','ba-adaptive'}&set(arms))
        self.assertEqual(3498,168*(len(arms)-1)+30+780)
