import json
import subprocess
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import recall


class RecallTests(unittest.TestCase):
    def test_requires_explicit_run(self):
        cmd = [sys.executable, str(Path(recall.__file__)), '-c', '16', '--hold', '6144',
               '--require-overlap', '--followup']
        dry = subprocess.run(cmd, capture_output=True, check=True)
        self.assertEqual(dry.stdout, b'')
        self.assertEqual(json.loads(dry.stderr)['turns'], [0, 1])

    def test_exact_context_boundary(self):
        cmd = [sys.executable, str(Path(recall.__file__)), '--tokens', '252000', '--hold']
        subprocess.run(cmd + ['10144'], capture_output=True, check=True)
        self.assertNotEqual(subprocess.run(cmd + ['10145'], capture_output=True).returncode, 0)

    def test_disallow_wrong_digits_and_separate_format(self):
        self.assertEqual(recall.answer_match('819204', '819204', 0), (True, True))
        self.assertEqual(recall.answer_match('819204Parcel', '819204', 0), (False, False))
        self.assertEqual(recall.answer_match('819204Parcel', '819204', 128), (True, False))
        self.assertEqual(recall.answer_match('819204\nParcel', '819204', 128), (True, True))
        for bad in ['', '819205', '8192040', 'The code is 819204']:
            self.assertEqual(recall.answer_match(bad, '819204', 128), (False, False))

    def test_independent_codes_and_prompt_reuse(self):
        a = SimpleNamespace(tokens=4096, seed=1671, turns=[0, 1], hold=128, concurrency=16)
        with patch.object(recall, 'log'), patch.object(recall, 'count', side_effect=lambda _, text: len(text.split())):
            items = [recall.prepare(a, i) for i in range(a.concurrency)]
        self.assertEqual(len({entry[0] for pair in items for entry in pair.values()}), 32)
        for pair in items:
            texts = [json.loads(pair[t][-1])['messages'][0]['content'] for t in (0, 1)]
            for turn in (0, 1):
                self.assertIn(pair[turn][0], texts[turn])
                self.assertEqual(pair[turn][2], a.tokens)
            self.assertEqual(texts[0].rsplit('What is', 1)[0], texts[1].rsplit('What is', 1)[0])
            self.assertNotEqual(texts[0], texts[1])

    def test_no_synthetic_overlap_from_serial_answers(self):
        rows = [dict(first=i + .1, start=i, end=i + .8, prompt_tokens=128, output_tokens=32,
                     ttft_s=.1, cached_tokens=None) for i in range(2)]
        report = recall.summarize(rows)
        self.assertEqual(report['all_streams_overlap_s'], 0)
        self.assertIsNone(report['cached_tokens'])


if __name__ == '__main__':
    unittest.main()
