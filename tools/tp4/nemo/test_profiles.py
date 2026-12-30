"""Offline profile checks. No request or model is needed."""
import tempfile
import unittest
from pathlib import Path

import profiles as p


class ProfileTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.out = Path(work.name)
        self.args = ["--out", str(self.out)]

    def test_isolation(self):
        p.main(self.args)
        self.assertEqual({d.name for d in self.out.iterdir()}, set(p.VARIANTS))
        base = p.BASE.read_text()
        self.assertEqual((self.out / "m2/serve.yaml").read_text(), base)
        for name, (depth, rows, adaptive, suffix) in p.VARIANTS.items():
            yaml = (self.out / name / "serve.yaml").read_text()
            self.assertIn(f"    num-speculative-tokens: {depth}\n", yaml)
            self.assertEqual("draft-coupling:" in yaml, bool(rows))
            self.assertEqual("draft-vocab:" in yaml, bool(rows))
            self.assertEqual("draft-window: adaptive" in yaml, adaptive and not rows)
            self.assertEqual("draft-depth: adaptive" in yaml, adaptive and bool(rows))
            self.assertEqual("draft-suffix:" in yaml, suffix)
            self.assertEqual((self.out / name / "runtime.env").read_bytes(), p.ENV.read_bytes())
            self.assertEqual(yaml.replace(p.settings(depth, rows, adaptive, suffix), p.DEPTH), base)

    def test_experiments(self):
        p.main(self.args + ["--experimental"])
        p.main(self.args + ["--check", "--experimental"])
        for name, flags in p.EXPERIMENTS.items():
            self.assertEqual((self.out / name / "serve.yaml").read_bytes(), p.BASE.read_bytes())
            lines = (self.out / name / "runtime.env").read_text().splitlines()
            self.assertEqual(lines, p.ENV.read_text().splitlines() + list(flags))
        with self.assertRaisesRegex(ValueError, "experimental flags"):
            p.main(self.args + ["--env", str(self.out / name / "runtime.env")])

    def test_combined_preserves_the_deployed_control(self):
        p.main(self.args + ["--experimental"])
        trial = self.out / "m2-shared-ar-keys"
        self.assertEqual((trial / "serve.yaml").read_bytes(), p.BASE.read_bytes())
        self.assertEqual((trial / "runtime.env").read_text().splitlines(),
                         p.ENV.read_text().splitlines() +
                         ["RADIANCE_NEMO_BF16_PREFILL=2", "RADIANCE_NEMO_STREAM_KEYS=1"])
        for flag in p.EXPERIMENTS[trial.name]:
            key = flag.split("=")[0]
            modified = self.out / "modified.env"
            modified.write_text(p.ENV.read_text().rstrip() + "\n" + key + "=0\n")
            with self.assertRaisesRegex(ValueError, "experimental flags"):
                p.main(self.args + ["--env", str(modified)])

    def test_changed_limits_fail(self):
        bad = self.out / "broken.yaml"
        bad.write_text(p.BASE.read_text().replace("max-num-seqs: 48", "max-num-seqs: 24"))
        with self.assertRaisesRegex(ValueError, "unexpected baseline"):
            p.main(self.args + ["--base", str(bad)])

    def test_busy_profiles_keep_history_limits_and_fixed_mtp2(self):
        p.main(self.args + ["--experimental"])
        control = (self.out / "m2-shared-ar-keys" / "runtime.env").read_text().splitlines()
        extra = []
        for name, flag in [("m2-mixed", "RADIANCE_NEMO_MIXED_OVERLAP=1"),
                           ("m2-busy", "RADIANCE_NEMO_MTP1_FROM=8"),
                           ("m2-busy-turn", "RADIANCE_NEMO_MIXED_TURN=1")]:
            extra.append(flag)
            self.assertEqual((self.out / name / "runtime.env").read_text().splitlines(), control + extra)
            self.assertEqual((self.out / name / "serve.yaml").read_bytes(), p.BASE.read_bytes())

    def test_prefix_trials_measure_the_same_workload(self):
        p.main(self.args + ["--prefix"])
        p.main(self.args + ["--prefix", "--check"])
        self.assertEqual({d.name for d in self.out.iterdir()}, set(p.PREFIX_PROFILES))
        for name, (slots, resume, flags) in p.PREFIX_PROFILES.items():
            text = (self.out / name / "serve.yaml").read_text()
            self.assertEqual(text.replace(f'    checkpoint-slots: {slots}\n    prefix-resume: {resume}\n'
                                          '    checkpoint-inside: "off"\n', '    checkpoint-slots: 48\n'),
                             p.BASE.read_text())
            lines = (self.out / name / "runtime.env").read_text().splitlines()
            self.assertEqual(lines, p.ENV.read_text().splitlines() + list(flags))
            self.assertIn("RADIANCE_PREFIX_TRACE_HEADER=X-Taibles-Prefix-Trace", lines)
            self.assertEqual("RADIANCE_SHARED_HEADS=1" in lines, resume == "nearest")
            self.assertEqual("RADIANCE_NEMO_TAIL_MIN=1024" in lines, name == "prefix-tail")
            self.assertEqual(slots, 48 if name == "prefix-control" else 192)

    def test_prefix_trials_require_clean_baselines(self):
        bad = self.out / "modified"
        bad.write_text(p.BASE.read_text() + "    prefix-resume: exact\n")
        with self.assertRaisesRegex(ValueError, "prefix baseline"):
            p.main(self.args + ["--prefix", "--base", str(bad)])
        bad.write_text(p.ENV.read_text().rstrip() + "\nRADIANCE_NEMO_TAIL_MIN=1024\n")
        with self.assertRaisesRegex(ValueError, "experimental flags"):
            p.main(self.args + ["--prefix", "--env", str(bad)])

    def test_rank_validation(self):
        rank = self.out / "ids"
        rank.write_text("0\n0\n")
        with self.assertRaises(ValueError):
            p.validate_vocab(rank)
        rank.write_text("".join(f"{i}\n" for i in reversed(range(262144))))
        p.validate_vocab(rank)


if __name__ == "__main__":
    unittest.main()
