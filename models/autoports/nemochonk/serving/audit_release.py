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


def check_gpqa_cases(run, cases, manifest):
    from ..eval import gpqa

    expected = {c["id"]: c for c in cases}
    compare([c["id"] for c in cases], manifest["task_ids"], "GPQA task order")
    with (run / "tasks.jsonl").open() as log:
        for line in log:
            row = json.loads(line)
            key = row["id"]
            if key not in expected:
                raise ValueError(f"Unexpected or repeated GPQA record {key}")
            case = expected.pop(key)
            compare(case, {k: row[k] for k in case}, f"GPQA record {key}")
            labels = gpqa.ANSWER.findall(row["content"])
            answer = labels[-1].upper() if labels else None
            compare(answer, row["prediction"], f"GPQA prediction {key}")
            compare(answer == case["gold"] and row["error"] is None, row["correct"], f"GPQA score {key}")
    if expected:
        raise ValueError(f"Missing {len(expected)} GPQA answers")


def check_gpqa(job, action):
    import hashlib

    from ..eval import gpqa
    from ..eval.common import SAMPLING, TASKS, snapshot

    run = job / action.action
    manifest = json.loads((run / "manifest.json").read_text())
    server = json.loads((job / "server.json").read_text())
    compare(server, json.loads(manifest["server_config"]), "saved GPQA server")
    budget = server["gpqa_budget"]
    profile = release.PROFILES[action.profile]
    cap = gpqa.CONVERSATION_CAP if action.profile == "conversation" else gpqa.GENERATION_CAP
    compare(action.action, manifest["task_set"], "GPQA task set")
    compare(launch.NAME, server["model"], "GPQA served model")
    compare(launch.NAME, manifest["model"], "GPQA endpoint model")
    compare(SAMPLING, server["sampling"], "GPQA server sampling")
    compare(TASKS["gpqa"]["revision"], manifest["dataset_revision"], "GPQA revision")
    dataset = snapshot("gpqa", "Idavidrein/gpqa", "gpqa_diamond.csv")
    compare(hashlib.sha256(dataset.read_bytes()).hexdigest(), manifest["csv_sha256"], "GPQA dataset")
    check_gpqa_cases(run, gpqa.selection(dataset, action.action, gpqa.OPTION_SEED), manifest)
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


def check_swe(job, action):
    import hashlib

    from ..eval.common import SAMPLING, TASKS
    from ..eval.swe_images import REPAIRED, REPAIRED_SHA, STOCK

    run = job / action.action
    manifest = json.loads((run / "manifest.json").read_text())
    server = json.loads((job / "server.json").read_text())
    compare(server, json.loads(manifest["server_config"]), "saved SWE server")
    compare(launch.NAME, server["model"], "served model")
    compare(SAMPLING, server["sampling"], "SWE sampling")
    subset = "short" if action.action == "swe-short" else action.action
    compare(action.action, manifest["task_set"], "SWE task set")
    compare(TASKS["swe"][subset], manifest["tasks"], "SWE task order")
    compare(TASKS["swe"]["revision"], manifest["dataset_revision"], "SWE revision")
    compare({"swebench": "4.1.0", "mini-swe-agent": "2.4.6"}, manifest["versions"], "SWE harness")
    compare(2, manifest["model_attempts"], "SWE retry policy")
    workers = release.PROFILES[action.profile].users
    if subset == "swe100":
        workers = 13 if action.profile == "extended" else 12
        compare(REPAIRED, manifest["image_tag"], "SWE image tag")
        evidence = manifest["image_evidence"]
        canonical = json.dumps(evidence, sort_keys=True, separators=(",", ":")).encode()
        compare(REPAIRED_SHA, hashlib.sha256(canonical).hexdigest(), "SWE image inventory")
        compare(evidence["parquet_sha256"], manifest["parquet_sha256"], "SWE parquet")
    else:
        compare(STOCK, manifest["image_tag"], "SWE image tag")
        compare(None, manifest.get("image_evidence"), "SWE stock images")
    compare(workers, manifest["workers"], "SWE concurrency")

    config = json.loads((run / "agent.yaml").read_text())
    compare(config, manifest["agent_config"], "SWE agent file")
    model = "openai/" + launch.NAME
    compare(model, manifest["model"], "SWE endpoint model")
    compare(model, config["model"]["model_name"], "SWE agent model")
    compare("swe_model.LoggedModel", config["model"]["model_class"], "SWE agent logger")
    compare({"step_limit": 250, "cost_limit": 0}, config["agent"], "SWE limits")
    compare(
        {"run_args": ["--rm", "--network", "bridge"], "container_timeout": "2h"}, config["environment"], "SWE network"
    )
    expected = {
        "temperature": SAMPLING["temperature"],
        "top_p": SAMPLING["top_p"],
        "extra_body": {key: SAMPLING[key] for key in ("min_p", "reasoning_effort")},
        "max_tokens": 16384,
        "timeout": 1800,
        "api_base": server["base"] + "/v1",
        "drop_params": False,
        "parallel_tool_calls": True,
    }
    compare(expected, config["model"]["model_kwargs"], "SWE generation")


def default_source(revision):
    """Allow reporting edits, but keep worker, kernels, harness and inputs at one revision."""
    model = Path(__file__).resolve().parents[1]
    paths = subprocess.check_output(
        ["git", "diff", "--no-ext-diff", "--no-renames", "--name-only", "-z", revision, "--", "."],
        cwd=model,
    )
    drift = [p for p in paths.decode().split("\0") if p and not p.endswith(".md")]
    if drift:
        raise ValueError(f"Model sources differ from {revision}: {drift}")
    spec = model.parents[2] / "bringup/run_spec.json"
    compare(spec.read_bytes(), (model / "run_spec.json").read_bytes(), "frozen run spec")


def check_defaults(action):
    if action.baseline or action.candidate or action.tuned or action.dry_run:
        raise ValueError("Expected the default release schedule and a real launch")
    if action.action in release.SWE + release.GPQA:
        compare(release.options([action.action]).profile, action.profile, "evaluation profile")


def check(job, plugin, *, defaults=False):
    job = job.resolve()
    rev, cmd = invocation(job)
    compare(["-m", release.__name__], cmd[1:3], "release entry point")
    compare(plugin, (job / "plugin_commit.txt").read_text().strip(), "plugin")
    action = release.options(cmd[3:])
    if defaults:
        check_defaults(action)
        default_source(rev)
    module, args = release.command(action)
    if module == "offline":
        options, expected = offline.resolve(args)
        data = json.loads((job / "offline.json").read_text())
        compare(expected, data["command"], "measurement parameters")
        actual = data["worker"]
    elif module in (
        "spec_sweep",
        "evaluate",
        "check_api",
        "check_turns",
        "check_long",
        "check_teacher",
        "check_distributions",
    ):
        serve = release.options(["serve", "--profile", action.profile, "--root", str(action.root)])
        serve.cache = action.cache
        serve.baseline = action.baseline
        serve.candidate = action.candidate
        serve.tuned = action.tuned
        options = launch.options(release.command(serve)[1])
        options.stats = job / "steps.jsonl"
        options.log_replies = module in ("evaluate", "check_api")
        options.teacher_replay = module in ("check_teacher", "check_distributions")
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
    if action.action in release.SWE:
        check_swe(job, action)
    return (job.name, rev, action.profile, action.action, len(worker(actual)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("jobs", nargs="+", type=Path)
    p.add_argument(
        "--defaults",
        action="store_true",
        help="Require release defaults, the original run spec and identical tracked model sources apart from Markdown",
    )
    a = p.parse_args()
    plugin = subprocess.check_output(
        ["git", "-C", launch.SPEC["stack"]["vllm_tt_plugin_checkout"], "rev-parse", "HEAD"], text=True
    ).strip()
    rows = [check(x, plugin, defaults=a.defaults) for x in a.jobs]
    if a.defaults:
        print("Verified the default schedule, task profiles, frozen run spec and tracked non-Markdown model files.\n")
    print(f"Worker settings verified against the release launcher and plugin `{plugin}`.\n")
    print("| Job | tt-metal revision | Profile | Measurement | Worker parameters |")
    print("|---|---|---|---|---:|")
    for row in rows:
        print("| " + " | ".join(map(str, row)) + " |")


if __name__ == "__main__":
    main()
