import unittest,tempfile
from pathlib import Path
from ba_control import Controller,planner,transition
from plan_b import arms,interleave
from suite_config import compression
class TestBA(unittest.TestCase):
    def test_plan(self):
        self.assertEqual(3804,sum(n*len(arms(b)) for b,n in [('appworld',168),('officebench',95),('8qa',100)]))
        for n in [512,2048]:
            a='o-ut-'+str(n)
            self.assertIn(a,arms('appworld'))
            self.assertEqual(compression('appworld',a,'m')['obs_summarization_threshold'],n)
        self.assertEqual(interleave([1,3],[2,4,5]),[1,2,3,4,5])
    def test_budget(self):
        with tempfile.TemporaryDirectory() as tmp:
            c=Controller(Path(tmp),'ba-fixed')
            for i in range(12):
                c.apply('summary',[{}, {},dict(role='user',content='{"id":'+str(i)+'} '+'x '*800)],'task')
            self.assertLessEqual(c.extra,1024)
            self.assertEqual(c.balance,0)
            self.assertEqual(c.counts['restore'],2)
    def test_planner(self):
        solve=planner(transition([([dict(state='120',action='restore')],True)]))
        self.assertEqual(solve('120',2,4)[0],'restore')
        self.assertEqual(solve('120',1,4)[0],'continue')
