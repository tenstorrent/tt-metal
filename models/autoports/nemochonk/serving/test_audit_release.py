# SPDX-License-Identifier: Apache-2.0
"""Release audit rejects failed, incomplete and drifted measurements."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from . import audit_release as audit
from . import launch, offline, release


class RecordedRun(unittest.TestCase):
    def setUp(self):
        t = TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.root = Path(t.name)
        self.job = self.root / "100-aaaaaaaaaa"
        self.job.mkdir()
        self.log = self.root / "jobs.log"
        self.command = ["python", "-m", release.__name__, "decode-one"]
        self.line = f"now {'a'*40} {self.job.name} {self.command}\n"
        self.log.write_text(self.line + f"end {self.job.name} 0\n")
        (self.job / "plugin_commit.txt").write_text("b" * 40)
        opt = release.options(self.command[3:])
        config, bench = offline.resolve(release.command(opt)[1])
        self.env, _ = launch.command(config, self.root)
        self.data = dict(command=bench, worker=audit.worker(self.env))

    def run_check(self, plugin="b" * 40):
        (self.job / "offline.json").write_text(json.dumps(self.data))
        return audit.check(self.job, plugin)

    def test_loaded(self):
        self.assertEqual(self.run_check()[2:4], ("standard", "decode-one"))
        self.data["worker"]["NEMO_GATE_FRACTION"] = "0"
        with self.assertRaisesRegex(ValueError, "GATE_FRACTION"):
            self.run_check()

    def test_invalid(self):
        with self.assertRaisesRegex(ValueError, "plugin"):
            self.run_check("c" * 40)
        self.data["command"].append("--extra")
        with self.assertRaisesRegex(ValueError, "parameters"):
            self.run_check()

    def test_job_status(self):
        self.log.write_text(self.line)
        with self.assertRaisesRegex(ValueError, "completion"):
            self.run_check()
        self.log.write_text(self.line + f"end {self.job.name} -9\n")
        with self.assertRaisesRegex(ValueError, "exited"):
            self.run_check()

    def test_view(self):
        def plan(model, tokenizer, port, pages=32):
            return audit.command_line(
                ["--model", model, "--tokenizer", tokenizer, "--port", port, "--block-size", str(pages)]
            )

        ref = plan("x", "x", "100")
        self.assertEqual(ref, plan("y", "y", "101"))
        self.assertNotEqual(ref, plan("y", "y", "101", 64))
        with self.assertRaisesRegex(ValueError, "scheduler text view"):
            plan("x", "y", "101")
