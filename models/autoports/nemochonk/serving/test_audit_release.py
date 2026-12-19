# SPDX-License-Identifier: Apache-2.0
"""Release audit rejects failed, incomplete and drifted measurements."""

import json
import shlex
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

    def test_validators(self):
        for action, profile in (("api", "standard"), ("turns", "conversation"), ("stagger", "conversation")):
            with self.subTest(action=action):
                replay = ["--load-log", str(self.root)] if action == "turns" else []
                command = ["python", "-m", release.__name__, action, *replay]
                self.log.write_text(f"now {'a'*40} {self.job.name} {command}\nend {self.job.name} 0\n")
                profile_options = release.options(["serve", "--profile", profile])
                _, args = release.command(profile_options)
                extra = "--log-replies" if action == "api" else "--dev-mode"
                options = launch.options([*args, extra])
                options.stats = self.job / "steps.jsonl"
                with TemporaryDirectory() as view:
                    env, argv = launch.command(options, view)
                if options.log_replies:
                    env["NEMO_REPLY_DIR"] = str(self.job / "replies")

                def write_log():
                    tokens = ["env", *(f"{k}={v}" for k, v in env.items()), *map(str, argv)]
                    (self.job / "output.log").write_text(shlex.join(tokens) + "\n")

                write_log()
                self.assertEqual(self.run_check()[2:4], (profile, action))
                env["VLLM_SERVER_DEV_MODE"] = "1" if action == "api" else "0"
                write_log()
                with self.assertRaisesRegex(ValueError, "VLLM_SERVER_DEV_MODE"):
                    self.run_check()

    def test_candidate_http(self):
        for profile in ("standard", "million"):
            with self.subTest(profile=profile):
                cmd = ["python", "-m", release.__name__, "http", "--profile", profile, "--candidate"]
                self.log.write_text(f"now {'a'*40} {self.job.name} {cmd}\nend {self.job.name} 0\n")
                for flag in (["--candidate"], []):
                    options = release.options(["serve", "--profile", profile, *flag])
                    config = launch.options(release.command(options)[1])
                    config.stats = self.job / "steps.jsonl"
                    with TemporaryDirectory() as view:
                        env, argv = launch.command(config, view)
                    tokens = ["env", *(f"{k}={v}" for k, v in env.items()), *map(str, argv)]
                    (self.job / "output.log").write_text(shlex.join(tokens) + "\n")
                    if flag:
                        self.assertEqual(self.run_check()[2:4], (profile, "http"))
                    else:
                        with self.assertRaisesRegex(ValueError, r"(model settings|vLLM arguments) differs"):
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
