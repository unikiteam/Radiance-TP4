"""Offline-only checks for the private benchmark. No sockets or real data."""
import argparse
import hashlib
import io
import json
import re
import tempfile
import unittest
import uuid
from pathlib import Path
from unittest.mock import patch

from prefix_bench import Trial, overlap, read_stream, trace


class MockTrial(Trial):
    def request(self, path, body=None, group=None):
        if path == '/stats':
            return dict(model=self.args.model, total_requests=len(self.rows), preemptions=0)
        if path == '/apply-template':
            return dict(prompt=repr(body['messages']))
        if path == '/tokenize':
            words = re.findall(r'\w+|[^\w\s]', (body['content'] if 'content' in body else repr(body['messages'])))
            return {'count':len(words), 'tokens': [int(hashlib.sha256(k.encode()).hexdigest()[:4],16) for k in words]}
        assert path == '/v1/chat/completions'
        prompt = len(self.tokens(body))+1
        entry = self.previous.get(group, [])
        row = dict(prompt=prompt, cached=overlap(entry,[-1]+self.tokens(body)), output=4, ttft_s=.01,
                   first_answer_s=.01, wall_s=.02, finish='stop')
        task = body['messages']
        if body.get('tool_choice'):
            fn = dict(name='lookup_receipt',arguments='{"ref":"DEMO"}')
            return row,dict(role='assistant', content='', tool_calls=[dict(id='ABCD12345', type='function',function=fn)])
        return row,dict(role='assistant', content=re.findall(r'\d{6}',str(task))[-1])

class TestCompare(unittest.TestCase):
    def test_trace(self):
        for i in range(100):
            self.assertEqual(uuid.UUID(trace(str(i))).version,4)
        self.assertEqual(len({trace(str(i)) for i in range(100)}),100)

    def test_stream(self):
        deltas = [dict(reasoning='early',reasoning_content='early'),dict(tool_calls=[
            dict(index=0,id='ABC',function=dict(name='lookup_receipt',arguments='{"ref":'))]),
            dict(tool_calls=[dict(index=0,function=dict(arguments='"DEMO"}'))])]
        events = [dict(choices=[dict(delta=d)]) for d in deltas]
        events += [dict(choices=[dict(finish_reason='tool_calls')]),
                   dict(usage=dict(prompt_tokens=21,completion_tokens=3,prompt_tokens_details={'cached_tokens':16}))]
        stream = [b'data: '+json.dumps(x).encode() for x in events] + [b'data: [DONE]']
        row, msg = read_stream(stream,0)
        self.assertEqual(row['cached'],16)
        self.assertEqual(msg['reasoning_content'],'early')
        self.assertEqual(json.loads(msg['tool_calls'][0]['function']['arguments']),{'ref':'DEMO'})

    @patch('http.client.HTTPConnection',side_effect=AssertionError('network forbidden'))
    def test_trial(self, _):
        with tempfile.TemporaryDirectory(dir='.') as tmp:
            args = argparse.Namespace(model='nemo-nano',seed='x',jobs=8,base_url='http://127.0.0.1:18001',
                                      out=Path(tmp)/'summary.json')
            with patch('sys.stdout',new=io.StringIO()):
                self.assertTrue(MockTrial(args).run())
            report = json.loads(args.out.read_text())
            self.assertEqual(len(report['rows']),117)
            self.assertEqual(report['cases']['oldest']['common'],8*4201)
            self.assertEqual(report['cases']['oldest']['at_least_4096'],8)
            self.assertEqual(report['cases']['agent_forced']['n'],2)
            self.assertNotIn('648294',json.dumps([r.get('content') for r in report['rows']]))
            args.base_url = 'http://127.0.0.1:8001'
            with self.assertRaises(RuntimeError):
                MockTrial(args)


if __name__ == '__main__':
    unittest.main()
