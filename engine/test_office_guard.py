"""Offline regression tests. Never run cached model-generated commands."""
import io,sys,tempfile,traceback,unittest
from contextlib import redirect_stdout,redirect_stderr
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from suite_config import ROOT,MODEL,split,rows
from suite_runtime import single_office_turn,task_output,fake,Gateway,trajectory

class OfficeGuard(unittest.TestCase):
    def test_isolate_streams(self):
        import colorama
        raw=io.StringIO()
        with redirect_stderr(raw):
            for _ in range(400):
                with task_output(io.StringIO()):
                    colorama.init()
                self.assertIs(sys.stderr,raw)
            with self.assertRaises(ValueError):
                with task_output(io.StringIO()):
                    colorama.init()
                    raise ValueError('test')
            self.assertIs(sys.stderr,raw)
            try:
                raise ValueError('Extra data')
            except ValueError:
                traceback.print_exc()
            self.assertIn('Extra data',raw.getvalue())

    def test_tagged_turn(self):
        a=fake("officebench","agent",1)
        b=fake("officebench","agent",2)
        self.assertEqual(single_office_turn(a+b+b),a)
        self.assertEqual(single_office_turn(a),a)
        bad='<action>broken</action>'+b
        self.assertEqual(single_office_turn(bad),bad)
        nested='<action>{"app":"system","action":"switch_app","args":{"s":"</action>"}}</action>'
        self.assertEqual(single_office_turn(nested+b),nested)

    def test_original_tasks(self):
        def generate(bench,role,i):
            if i==1:
                return fake(bench,role,1)+fake(bench,role,2)*2
            return fake(bench,role,i)
        with tempfile.TemporaryDirectory(dir=ROOT/'.tmp') as temp,patch('suite_runtime.fake',generate):
            g=Gateway(SimpleNamespace(mode='smoke',model=MODEL),Path(temp))
            for tid in ['1-13_0','1-13_1']:
                job=('officebench','test',split('officebench','test')[tid],'full','full',{})
                r=trajectory(g,*job)
                self.assertEqual(r['stop'],'task_completed')
                self.assertEqual(r['steps'],3)
                folder=g.base/'officebench/test/full'/tid
                self.assertEqual(len(list(rows(folder/'turn_limits.jsonl'))),1)
                self.assertEqual(trajectory(g,*job),r)
            self.assertEqual(g.calls,0)

if __name__=='__main__':
    unittest.main()
