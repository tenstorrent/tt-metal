# SPDX-License-Identifier: Apache-2.0
"""Verify recorded workers and physical launch parameters against release defaults.

Run on the CPU from the same checkout and HF_HOME. Supply completed job
directories from one release. The printed revision column identifies the
actual commits, even if a later job changed only reporting code.
"""
import argparse
import ast
import json
import shlex
import subprocess
import tempfile
from pathlib import Path

from . import launch, offline, release


def invocation(job):
    found = None
    for line in (job.parent / "jobs.log").read_text().splitlines():
        fields = line.split(maxsplit=3)
        if len(fields) == 4 and fields[2] == job.name:
            if found is not None or not job.name.endswith("-" + fields[1][:10]):
                raise ValueError(f"Ambiguous source for {job}")
            found = (fields[1], ast.literal_eval(fields[3]))
        elif found and len(fields) == 3 and fields[1] == job.name:
            if fields[2] != "0":
                raise ValueError(f"{job} exited with {fields[2]}")
            return found
    raise ValueError(f"Missing start or completion for {job}")


def compare(expected, actual, what):
    if expected != actual:
        if isinstance(actual, dict):
            keys = sorted(
                k
                for k in actual.keys() | expected.keys()
                if k not in actual or k not in expected or actual[k] != expected[k]
            )
            raise ValueError(f"{what} differs in {keys}")
        raise ValueError(f"{what} differs, expected {expected}, found {actual}")


def worker(environment):
    # Burst coalescing uses a fresh scheduler config directory at launch.
    return {k: (Path(v).name if k == "NEMO_BURST_HINT" else v) for k, v in environment.items() if k.startswith("NEMO_")}


def command_line(args):
    result = list(args)
    view = result[result.index("--model") + 1]
    compare(view, result[result.index("--tokenizer") + 1], "scheduler text view")
    for name in ("--model", "--tokenizer", "--port"):
        result[result.index(name) + 1] = name[2:]
    return result


def server_log(job):
    with (job / "output.log").open() as f:
        line = next((l for l in f if l.startswith("env ")), None)
    if not line:
        raise ValueError(f"No launch in {job}")
    tokens = shlex.split(line)
    start = tokens.index("-m") - 1
    return dict(arg.split("=", 1) for arg in tokens[1:start]), tokens[start:]


def check_gpqa(job, action):
    from ..eval import gpqa
    from ..eval.common import SAMPLING

    manifest = json.loads((job / action.action / "manifest.json").read_text())
    server = json.loads((job / "server.json").read_text())
    compare(server, json.loads(manifest["server_config"]), "saved GPQA server")
    budget = server["gpqa_budget"]
    profile = release.PROFILES[action.profile]
    cap = gpqa.CONVERSATION_CAP if action.profile == "conversation" else gpqa.GENERATION_CAP
    compare(action.action, manifest["task_set"], "GPQA task set")
    compare(profile.users, manifest["workers"], "GPQA concurrency")
    compare(SAMPLING, manifest["sampling"], "GPQA sampling")
    compare(gpqa.OPTION_SEED, manifest["option_seed"], "GPQA shuffle")
    compare(gpqa.OPTION_SEED, budget["option_seed"], "GPQA recorded shuffle")
    compare(cap, manifest["max_tokens"], "GPQA generation cap")
    compare(cap, budget["max_tokens"], "GPQA server cap")
    compare(int(action.action[4:]), budget["prompts"], "GPQA problem count")
    compare(budget["prompts"], len(set(manifest["task_ids"])), "GPQA unique problems")
    compare(budget["maximum_prompt"] + cap, budget["minimum_context"], "GPQA context budget")
    if budget["minimum_context"] > profile.context:
        raise ValueError("GPQA would be context limited")


def check(job, plugin):
    job = job.resolve()
    rev, cmd = invocation(job)
    compare(["-m", release.__name__], cmd[1:3], "release entry point")
    compare(plugin, (job / "plugin_commit.txt").read_text().strip(), "plugin")
    action = release.options(cmd[3:])
    module, args = release.command(action)
    if module == "offline":
        options, expected = offline.resolve(args)
        data = json.loads((job / "offline.json").read_text())
        compare(expected, data["command"], "measurement parameters")
        actual = data["worker"]
    elif module in ("spec_sweep", "evaluate", "check_api", "check_turns", "check_long"):
        serve = release.options(["serve", "--profile", action.profile, "--root", str(action.root)])
        serve.cache = action.cache
        serve.candidate = action.candidate
        options = launch.options(release.command(serve)[1])
        options.stats = job / "steps.jsonl"
        options.log_replies = module in ("evaluate", "check_api")
        options.dev_mode = module in ("check_turns", "check_long")
        actual, argv = server_log(job)
    else:
        raise ValueError(f"Unsupported measurement {module}")
    with tempfile.TemporaryDirectory() as view:
        env, command = launch.command(options, view)
    if module != "offline":
        if options.log_replies:
            env["NEMO_REPLY_DIR"] = str(job / "replies")
        compare(command_line(command), command_line(argv), "vLLM arguments")
        for field in ("MESH_DEVICE", "TT_MODEL_CLASS_OVERRIDES", "VLLM_PLUGINS", "VLLM_SERVER_DEV_MODE"):
            compare(env[field], actual[field], field)
    compare(worker(env), worker(actual), "model settings")
    if action.action in release.GPQA:
        check_gpqa(job, action)
    return (job.name, rev, action.profile, action.action, len(worker(actual)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("jobs", nargs="+", type=Path)
    a = p.parse_args()
    plugin = subprocess.check_output(
        ["git", "-C", launch.SPEC["stack"]["vllm_tt_plugin_checkout"], "rev-parse", "HEAD"], text=True
    ).strip()
    rows = [check(x, plugin) for x in a.jobs]
    print(f"Worker settings verified against the release launcher and plugin `{plugin}`.\n")
    print("| Job | tt-metal revision | Profile | Measurement | Worker parameters |")
    print("|---|---|---|---|---:|")
    for row in rows:
        print("| " + " | ".join(map(str, row)) + " |")


if __name__ == "__main__":
    main()
