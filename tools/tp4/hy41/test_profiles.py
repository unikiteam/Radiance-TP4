import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from profiles import CASES, CTX, Case, HERE, render


class Profiles(unittest.TestCase):
    def test_control_and_limits(self):
        yml, env = render(CASES["control"])
        self.assertEqual(yml, (HERE / "control.yaml").read_text())
        self.assertEqual(env, "ROCR_VISIBLE_DEVICES=0,1,2,3\nRADIANCE_HY4_INDEXER=fp8\n")
        for name, spec in CASES.items():
            yml, env = render(spec)
            flags = dict(s.split("=", 1) for s in env.splitlines())
            self.assertIn("  host: 127.0.0.1\n  port: 11437\n", yml)
            self.assertIn("    max-num-seqs: 16\n", yml)
            self.assertIn("    max-queued-requests: 1024\n", yml)
            self.assertEqual("RADIANCE_HY4_SHARED_KV" in flags, spec.shared)
            self.assertEqual("RADIANCE_HY4_STREAM_PREFIX" in flags, spec.archive)
            self.assertEqual("RADIANCE_HY4_GATED_I8" in flags, name == "gate-i8")
            self.assertEqual("    draft-short-from: 4\n" in yml, spec.short)
            self.assertEqual("    prefix-resume: nearest\n" in yml, spec.heads)
            self.assertEqual("    kv-streaming: 524288\n" in yml, bool(spec.contexts))
            if spec.contexts:
                self.assertIn(f"    kv-host-tokens: {spec.contexts * CTX}\n", yml)
                budget = 12 if name == "mixed-12" else spec.contexts
                self.assertEqual(int(flags["RADIANCE_LONG_TOKEN_BUDGET"]), budget * CTX)
                self.assertEqual(int(flags["RADIANCE_SHORT_SLOTS"]), spec.reserve)
                self.assertIn(f"    prefix-cache-mib: {32768 if spec.archive else 0}\n", yml)
            else:
                self.assertNotIn("RADIANCE_LONG_TOKEN_BUDGET", flags)

    def test_refuse_unbounded_or_unsupported_trials(self):
        for spec in (Case(8, archive=True), Case(16), Case(17, shared=True), Case(shared=True),
                     Case(2), Case(8, reserve=8)):
            with self.assertRaises(ValueError):
                render(spec)

    def test_files_are_deterministic_and_never_overwrite(self):
        with tempfile.TemporaryDirectory() as root:
            out = Path(root) / "profiles"
            cmd = [sys.executable, str(HERE / "profiles.py"), str(out)]
            subprocess.run(cmd, check=True)
            self.assertEqual(set(os.listdir(out)), set(CASES))
            target = out / "combined-16" / "serve.yaml"
            self.assertEqual(target.read_text(), render(CASES["combined-16"])[0])
            target.write_text("changed")
            self.assertNotEqual(subprocess.run(cmd, capture_output=True).returncode, 0)
            self.assertEqual(target.read_text(), "changed")


if __name__ == "__main__":
    unittest.main()
