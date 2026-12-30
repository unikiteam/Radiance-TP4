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
    @patch('bench.urllib.request.urlopen')
    def test_copy_and_sampled_draft(self, http):
        sent = []
        def reply(request, timeout):
            sent.append(json.loads(request.data))
            return stream()
        http.side_effect = reply
        opts = ['--run', '--task', 'copy', '--temperature', '1', '--concurrency', '2']
        a, b = cli(*opts), cli(*opts)
        self.assertEqual(a['plan'], b['plan'])
        self.assertEqual(a['plan']['task'], 'copy')
        self.assertTrue(all('Copy the records' in r['messages'][0]['content'] for r in sent))
        self.assertTrue(all(r['temperature'] == 1 for r in sent))
        self.assertEqual(len({r['seed'] for r in sent[:2]}), 2)
        self.assertEqual(sorted(r['seed'] for r in sent[:2]), sorted(r['seed'] for r in sent[2:]))
        cli('--run')
        self.assertEqual(sent[-1]['temperature'], 0)
        self.assertNotIn('seed', sent[-1])

    def test_sse_fields_and_trailing_usage(self):
        for first in ('reasoning_content', 'reasoning', 'content'):
            # Ignore role and empty deltas. Read the clock for nonempty deltas and DONE.
            row = bench.measure(stream(first), 10, iter([12, 13.5, 14]).__next__)
            self.assertEqual((row['ttft_s'], row['elapsed_s'], row['client_decode_tps']), (2, 4, 2))
            self.assertEqual(row['max_stream_gap_s'], 1.5)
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
        rows = [bench.measure(stream(), 0, iter(times).__next__) for times in [(1, 2, 3), (2, 3, 4), (3, 3.5, 5)]]
        report = bench.summarize(rows)
        self.assertEqual(report['peak_overlapping_streams'], 2)
        self.assertEqual(report['effective_input_tps'], 64)
        self.assertEqual(report['end_to_end_output_tps'], 3)
        self.assertEqual(report['cached_tokens'], 48)
        rows[1]['cached_tokens'] = None
        self.assertIsNone(bench.summarize(rows)['cached_tokens'])

    @patch('bench.urllib.request.urlopen')
    def test_dry_run_never_contacts_tokenizer_or_server(self, http):
        self.assertEqual(cli('--radiance-metrics', '--concurrency', '16', '--prompt-tokens', '252000')['sent'], 0)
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

    @patch('bench.urllib.request.urlopen')
    def test_burst_metrics_exclude_previous_requests_and_other_models(self, http):
        def snapshot(n):
            model = 'model_name="test-model",engine="0"'
            lines = ['radiance:decode_tokens_total{model_name="other",engine="0"} 120',
                     f'radiance:prefill_tokens_total{{{model}}} {n * 48}',
                     f'radiance:decode_tokens_total{{{model}}} {n * 5}',
                     f'radiance:kv_stream_misses_total{{{model}}} {n * 2}',
                     f'radiance:kv_stream_bytes_total{{{model},dir="in"}} {n * 5248}',
                     f'radiance:kv_stream_bytes_total{{{model},dir="out"}} {n * 111}',
                     f'radiance:draft_tokens_total{{{model}}} {n * 4}',
                     f'radiance:draft_accepted_total{{{model}}} {n * 2 + 3}']
            if n > 10:
                lines += [f'radiance:draft_position_reached_total{{{model},position="0"}} 3',
                          f'radiance:draft_position_accepted_total{{{model},position="0"}} 2']
            return io.BytesIO('\n'.join(lines).encode())
        http.side_effect = [snapshot(10), stream(), snapshot(11)]
        results = cli('--run', '--radiance-metrics')['initial']
        self.assertEqual(http.call_args_list[0].args[0].full_url, 'http://127.0.0.1:8000/metrics')
        engine = results['summary']['engine']
        self.assertEqual(engine['decode_tokens'], 5)
        self.assertEqual(engine['draft_acceptance'], 0.5)
        self.assertEqual(engine['acceptance.0'], 2/3)
        self.assertEqual(engine['kv_stream_bytes'], 5248)
        self.assertEqual(engine['bytes_per_stream_miss'], 2624)
        self.assertEqual(results['summary']['p95_ttft_s'], results['requests'][0]['ttft_s'])
        self.assertEqual(results['summary']['max_stream_gap_s'], results['requests'][0]['max_stream_gap_s'])

    def test_counter_reset(self):
        with self.assertRaisesRegex(ValueError, 'reset'):
            bench.counters({'decode_tokens': 100}, {'decode_tokens': 1})

    def test_token_count_calibration(self):
        args = bench.argparse.Namespace(prompt_tokens=252000, seed=13)
        def tokenizer(text):
            return 24 + len(text.split())
        text = bench.prompt(args, 0, tokenizer)
        self.assertEqual(tokenizer(text), args.prompt_tokens)
        self.assertNotEqual(text, bench.prompt(args, 1, tokenizer))


if __name__ == '__main__':
    unittest.main()
