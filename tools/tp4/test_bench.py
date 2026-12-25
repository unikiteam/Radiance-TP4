"""Offline checks for bench.py. Every HTTP response is simulated."""
import contextlib
import io
import json
import unittest
from unittest.mock import patch

import bench


def stream(first='reasoning_content', usage=True, done=True):
    usage_data = dict(prompt_tokens=64, completion_tokens=5,
                      prompt_tokens_details={'cached_tokens': 16},
                      completion_tokens_details={'reasoning_tokens': 2})
    events = [{'choices': [{'delta': d}]} for d in
              [{'role': 'assistant'}, {'content': ''}, {first: 'thought'}, {'content': 'answer'}]]
    if usage:
        events.append({'usage': usage_data, 'choices': []})
    data = b': ping\r\n\r\n' + b''.join(b'data: ' + json.dumps(e).encode() + b'\r\n\r\n' for e in events)
    return io.BytesIO(data + (b'data: [DONE]\n\n' if done else b''))


def cli(*flags):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        bench.main(['--model', 'test-model', *flags])
    return json.loads(out.getvalue())


class TestBench(unittest.TestCase):
    def test_sse_fields_and_trailing_usage(self):
        for first in ('reasoning_content', 'reasoning', 'content'):
            # Ignore role and empty deltas. Only the first text and DONE read the clock.
            row = bench.measure(stream(first), 10, iter([12, 14]).__next__)
            self.assertEqual((row['ttft_s'], row['elapsed_s'], row['client_decode_tps']), (2, 4, 2))
            self.assertEqual((row['input_tokens'], row['output_tokens']), (64, 5))
            self.assertEqual((row['cached_tokens'], row['reasoning_tokens']), (16, 2))

    def test_multiline_sse(self):
        raw = io.BytesIO(b'event: response\ndata: {\ndata: "value":1}\n\n')
        self.assertEqual([json.loads(m) for m in bench.events(raw)], [{'value': 1}])

    def test_incomplete_streams_do_not_produce_metrics(self):
        for lines in (stream(done=False), stream(usage=False), [b'data: {"error":{}}\n', b'\n']):
            with self.assertRaises(ValueError):
                bench.measure(lines, 0)

    def test_overlap_and_aggregate_rates(self):
        rows = [bench.measure(stream(), 0, iter(times).__next__) for times in [(1, 3), (2, 4), (3, 5)]]
        report = bench.summarize(rows)
        self.assertEqual(report['peak_overlapping_streams'], 2)
        self.assertEqual(report['effective_input_tps'], 64)
        self.assertEqual(report['end_to_end_output_tps'], 3)
        self.assertEqual(report['cached_tokens'], 48)
        rows[1]['cached_tokens'] = None
        self.assertIsNone(bench.summarize(rows)['cached_tokens'])

    @patch('bench.urllib.request.urlopen')
    def test_dry_run_never_contacts_tokenizer_or_server(self, http):
        self.assertEqual(cli('--concurrency', '16', '--prompt-tokens', '252000')['sent'], 0)
        http.assert_not_called()

    @patch('bench.urllib.request.urlopen')
    def test_unique_inputs_reproducible_across_runs(self, http):
        calls = []
        def reply(request, timeout):
            body = json.loads(request.data)
            calls.append(body['messages'][0]['content'])
            self.assertEqual(request.full_url, 'http://127.0.0.1:8000/v1/chat/completions')
            self.assertTrue(body['stream_options']['include_usage'])
            return stream()
        http.side_effect = reply
        opts = ['--run', '--concurrency', '3', '--followup']
        a, b = cli(*opts), cli(*opts)
        hashes = lambda r: [x['prompt_sha256'] for x in r['initial']['requests']]
        self.assertEqual(hashes(a), hashes(b))
        self.assertEqual(len(set(hashes(a))), 3)
        self.assertNotEqual(hashes(a), hashes(cli(*opts, '--seed', '2')))
        self.assertEqual(a['followup']['summary']['output_tokens'], 15)
        self.assertTrue(all(any(f.startswith(s) for f in calls[3:6]) for s in calls[:3]))
        self.assertNotIn('thought', json.dumps(a))

    @patch('bench.urllib.request.urlopen', side_effect=lambda *a, **k: stream())
    def test_short_output_rejected_in_fixed_mode(self, http):
        with self.assertRaisesRegex(ValueError, 'fixed-length'):
            cli('--run', '--ignore-eos')

    def test_token_count_calibration(self):
        args = bench.argparse.Namespace(prompt_tokens=252000, seed=13)
        def tokenizer(text):
            return 24 + len(text.split())
        text = bench.prompt(args, 0, tokenizer)
        self.assertEqual(tokenizer(text), args.prompt_tokens)
        self.assertNotEqual(text, bench.prompt(args, 1, tokenizer))


if __name__ == '__main__':
    unittest.main()
