# SPDX-License-Identifier: Apache-2.0
"""Release audit rejects failed, incomplete and drifted measurements."""

import json
import shlex
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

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

    def test_defaults(self):
        for key in [*release.SWE, *release.GPQA, "http", "accuracy"]:
            audit.check_defaults(release.options([key]))
        for argv in (
            ["gpqa198", "--profile", "standard"],
            ["swe100", "--profile", "conversation"],
            ["http", "--candidate"],
            ["http", "--tuned"],
            ["http", "--baseline"],
            ["http", "--dry-run"],
        ):
            with self.subTest(argv=argv), self.assertRaises(ValueError):
                audit.check_defaults(release.options(argv))

    def test_frozen_model(self):
        with patch.object(
            audit.subprocess, "check_output", return_value=b"models/autoports/nemochonk/REPORT.md\0"
        ), patch.object(Path, "read_bytes", return_value=b"{}"):
            audit.default_source("a" * 40)
        with patch.object(audit.subprocess, "check_output", return_value=b"models/autoports/nemochonk/tt/code.cpp\0"):
            with self.assertRaisesRegex(ValueError, "sources"):
                audit.default_source("a" * 40)
        with patch.object(audit.subprocess, "check_output", return_value=b""), patch.object(
            Path, "read_bytes", side_effect=[b"{}", b'{"other":1}']
        ):
            with self.assertRaisesRegex(ValueError, "frozen run spec"):
                audit.default_source("a" * 40)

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
        self.check_historical_http("--candidate")

    def test_baseline_http(self):
        self.check_historical_http("--baseline")

    def check_historical_http(self, schedule):
        for profile in ("standard", "million"):
            with self.subTest(profile=profile):
                cmd = ["python", "-m", release.__name__, "http", "--profile", profile, schedule]
                self.log.write_text(f"now {'a'*40} {self.job.name} {cmd}\nend {self.job.name} 0\n")
                for flag in ([schedule], []):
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

    def test_gpqa_cases(self):
        cases = [dict(id="one", prompt="p1", gold="B"), dict(id="two", prompt="p2", gold="D")]
        manifest = dict(task_ids=["one", "two"])
        first = dict(**cases[0], content="Answer: A\nAnswer: B", prediction="B", correct=True, error=None)
        second = dict(**cases[1], content="...", prediction=None, correct=False, error=None)

        def check(*rows):
            (self.job / "tasks.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
            audit.check_gpqa_cases(self.job, cases, manifest)

        check(second, first)
        for field, value in (
            ("prompt", "other"),
            ("gold", "C"),
            ("prediction", "A"),
            ("correct", False),
            ("content", "B"),
        ):
            with self.subTest(field=field), self.assertRaises(ValueError):
                check({**first, field: value}, second)
        with self.assertRaisesRegex(ValueError, "repeated"):
            check(first, second, first)
        with self.assertRaisesRegex(ValueError, "Missing"):
            check(first)
        manifest["task_ids"].reverse()
        with self.assertRaisesRegex(ValueError, "order"):
            check(first, second)

    def test_swe_policy(self):
        from ..eval.common import SAMPLING, TASKS
        from ..eval.swe_images import REPAIRED, STOCK

        dest = self.job / "swe-short"
        dest.mkdir()
        server = json.dumps(dict(model=launch.NAME, base="http://localhost", sampling=SAMPLING))
        (self.job / "server.json").write_text(server)
        model = "openai/" + launch.NAME
        generation = dict(
            temperature=1.0,
            top_p=1.0,
            extra_body=dict(min_p=0.005, reasoning_effort="max"),
            max_tokens=16384,
            timeout=1800,
            drop_params=False,
            api_base="http://localhost/v1",
            parallel_tool_calls=True,
        )
        config = dict(
            agent=dict(step_limit=250, cost_limit=0),
            environment=dict(run_args=["--rm", "--network", "bridge"], container_timeout="2h"),
            model=dict(model_name=model, model_class="swe_model.LoggedModel", model_kwargs=generation),
        )
        record = dict(
            model=model,
            server_config=server,
            task_set="swe-short",
            tasks=TASKS["swe"]["short"],
            dataset_revision=TASKS["swe"]["revision"],
            versions={"swebench": "4.1.0", "mini-swe-agent": "2.4.6"},
            model_attempts=2,
            workers=16,
            image_tag=STOCK,
            agent_config=config,
        )

        def check(**overrides):
            (dest / "manifest.json").write_text(json.dumps({**record, **overrides}))
            (dest / "agent.yaml").write_text(json.dumps(config))
            audit.check_swe(self.job, release.options([dest.name]))

        check()
        with self.assertRaisesRegex(ValueError, "task order"):
            check(tasks=record["tasks"][::-1])
        with self.assertRaisesRegex(ValueError, "concurrency"):
            check(workers=8)
        generation["max_tokens"] -= 1
        with self.assertRaisesRegex(ValueError, "generation"):
            check()
        dest = self.job / "swe100"
        dest.mkdir()
        with self.assertRaisesRegex(ValueError, "image inventory"):
            check(task_set=dest.name, tasks=TASKS["swe"][dest.name], image_tag=REPAIRED, image_evidence={})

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
