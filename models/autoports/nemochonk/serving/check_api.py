# SPDX-License-Identifier: Apache-2.0
"""Run an unmodified external tt-inference-server parameter suite in a dedicated venv."""

import argparse
import json
import os
import subprocess
from pathlib import Path

from ..eval.common import dump
from .api_diagnostics import penalties, send
from .api_evidence import evidence, replay
from .check_server import server
from .launch import NAME
from .sweep import flags, settings, step_counts

SUITE = "560d03fc50f80b6ddbe7870872edc37c89c18bbf"
TASK = "vllm_chat_completions"


def suite_command(home, base, output):
    return [
        str(home / "api-venv" / "bin" / "python"),
        "-B",
        "-m",
        "pytest",
        "-c",
        "pyproject.toml",
        "--confcutdir=.",
        "--rootdir=.",
        "-q",
        "-p",
        "no:cacheprovider",
        "llm_module/test_vllm_chat_completions.py",
        "--endpoint-url",
        f"{base}/v1/chat/completions",
        "--model-name",
        NAME,
        f"--output-path={output}",
        "--task-name",
        TASK,
    ]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    settings(p, users=16, context=4096)
    p.add_argument("home", type=Path, help="Absolute path to eval/_local containing api-venv and tt-inference-server")
    p.add_argument("--device-penalties", action="store_true")
    p.add_argument("--collect", action="store_true", help="Only collect tests on CPU")
    p.add_argument(
        "--diagnostics",
        action="store_true",
        help="After the suite, probe penalty and stop behavior and replay short echo and seed checks with room for reasoning",
    )
    args = p.parse_args()
    home = args.home.resolve()
    suite = (home / "tt-inference-server").resolve()
    rev = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=suite, text=True).strip()
    if rev != SUITE:
        raise RuntimeError(f"Expected suite {SUITE}, found {rev}")
    options = [*flags(args), "--log-replies"]
    if args.device_penalties:
        options.append("--device-penalties")
    env = dict(os.environ, PYTHONPATH=str(suite), OPENAI_API_KEY="EMPTY")
    output = Path.cwd()
    stats = output / "steps.jsonl"
    if args.collect:
        cmd = [*suite_command(home, "http://127.0.0.1:8187", output), "--collect-only"]
        subprocess.run(cmd, cwd=suite, env=env, check=True)
        return
    with server(options, ready_timeout=args.ready_timeout, stats=stats) as base:
        cmd = suite_command(home, base, output)
        dump(output / "server.json", dict(flags=options, suite=rev, command=cmd))
        status = subprocess.run(cmd, cwd=suite, env=env, check=False)
        if stats.exists():
            counts = step_counts(stats)
            dump(output / "accounting.json", counts)
            print("API test step counts", counts, flush=True)
        report = json.loads((output / f"parameter_report_{TASK}.json").read_text())
        total = sum(map(len, report["results"].values()))
        if total != 22:
            raise RuntimeError(f"Expected 22 test results, found {total}")
        groups = evidence(output, report)
        dump(output / "api-evidence.json", groups)
        if args.diagnostics:
            replay(output, base, groups)
            # Keep the suite request count, accounting and raw verdicts
            # separate from the repeated-token decision boundary test.
            result = penalties(lambda body: send(base, "completions", body))
            dump(output / "penalties.json", result)
            print("Controlled penalties", result["probes"], flush=True)
    raise SystemExit(status.returncode)


if __name__ == "__main__":
    main()
