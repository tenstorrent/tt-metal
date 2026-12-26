#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Run one eval against the served model. EVALS.md has the setups, their sources and the expected times.

    evals/run_eval.py gpqa10              --port 8000 --concurrency 10 --label build3
    evals/run_eval.py swe-bench-pro-short --port 8000 --concurrency 2  --label build3
    evals/run_eval.py deepswe             --port 8000 --concurrency 8  --label ship
    evals/run_eval.py terminal-bench | gpqa | omniscience ...

Writes <work>/results/<eval>/<label>/: flags.json, tasks.json, replies.jsonl, the harness's own files, score.md,
scan.md. The same command again continues after an interruption; other flags need another label. --rerun-errors
also runs again the trials that ended in a harness error (never a timeout or a wrong answer).
"""
import argparse
import json
import os
import signal
import subprocess
import sys
import time
import tomllib
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
WORK = Path(os.environ.get("EVALS_WORK", REPO.parent / "work/evals"))
PYTHON = WORK / "venvs/evals/bin/python"
HARBOR = WORK / "venvs/harbor/bin/harbor"

MODEL = "muse-glimmer-1.5-30b"  # what the harnesses call it; proxy.py puts the server's name in
SAMPLING = {"temperature": 1.0, "top_p": 0.95, "top_k": 64, "reasoning_effort": "xhigh"}  # the card
QA_MAX_TOKENS = 120_000  # no cap on the card; this is the smallest served context less the prompt
AGENT_MAX_TOKENS = 65_536  # per call; configs/mini.yaml has the same number
QA = ("gpqa10", "gpqa", "omniscience")
SWE = ("deepswe", "swe-bench-pro-short")
# Failures of the host or the harness, not of the model. Timeouts of the agent are the model's.
RETRY = (
    "AgentSetupTimeoutError",
    "EnvironmentStartTimeoutError",
    "NetworkConnectionError",
    "ApiConnectionClosedError",
    "ApiInternalServerError",
    "VerifierTimeoutError",
    "RewardFileNotFoundError",
    "DownloadVerifierDirError",
    "AddTestsDirError",
)


def keep_slow_replies() -> None:
    """Harbor's network sidecar (gost) reads HTTP with a 15 s timeout. When a reply took longer it sent everything the
    connection had carried so far to the server again, and the agent got answers to its own old, shorter history. A long
    read timeout stops that; the network policy, its allowlist and its DNS filter stay as they are."""
    env = next((WORK / "venvs/harbor/lib").glob("python3*")) / "site-packages/harbor/environments"
    path = env / "docker/harbor-docker-egress-control-sidecar/gost.yaml"
    text, key = path.read_text(), "        sniffing: true\n"
    if "readTimeout" in text:
        return
    if text.count(key) != 1:
        sys.exit(f"{path} is not the version this fix was written for")
    path.unlink()  # it may be a hard link into uv's cache
    path.write_text(text.replace(key, key + "        readTimeout: 24h\n"))


def get(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=30) as r:
        return json.load(r)


def harbor_run(name: str, out: Path, flags: dict, max_model_len: int) -> list[str]:
    base = f"http://{'127.0.0.1' if name == 'terminal-bench' else '172.17.0.1'}:{flags['proxy_port']}/v1"
    cmd = [str(HARBOR), "run", "-y", "-q", "-p", str(WORK / "tasksets" / name), "-o", str(out), "--job-name", "job"]
    cmd += ["-n", str(flags["concurrency"]), "-m", f"hosted_vllm/{MODEL}", "--base-url", base]
    cmd += ["--ae", "MSWEA_API_KEY=none", "--agent-setup-timeout-multiplier", "4", "--max-retries", "2"]
    for error in RETRY:
        cmd += ["--retry-include", error]
    if flags["agent_timeout_multiplier"] != 1.0:
        cmd += ["--agent-timeout-multiplier", str(flags["agent_timeout_multiplier"])]
    if name in SWE:
        return cmd + ["-a", "harbor_agent:PinnedMiniSwe", "--ak", f"config_file={HERE / 'configs/mini.yaml'}"]
    info = {
        "max_input_tokens": max_model_len,
        "max_output_tokens": AGENT_MAX_TOKENS,
        "input_cost_per_token": 0.0,
        "output_cost_per_token": 0.0,
    }
    call = {"top_p": SAMPLING["top_p"], "extra_body": {"top_k": SAMPLING["top_k"]}, "max_tokens": AGENT_MAX_TOKENS}
    call |= {"timeout": 10800, "max_retries": 0}
    cmd += ["-a", "terminus-2", "--ak", "max_turns=250", "--ak", f"temperature={SAMPLING['temperature']}"]
    cmd += ["--ak", f"reasoning_effort={SAMPLING['reasoning_effort']}", "--ak", "interleaved_thinking=true"]
    cmd += ["--ak", 'session_id_headers=["X-Session-ID"]']
    return cmd + ["--ak", f"model_info={json.dumps(info)}", "--ak", f"llm_call_kwargs={json.dumps(call)}"]


def harbor(cmd: list[str], log: Path) -> None:
    env = os.environ | {"PYTHONPATH": f"{HERE}:{WORK / 'src/SWE-bench_Pro-os/v2/tooling'}"}
    with log.open("a") as f:
        f.write(f"\n$ {' '.join(cmd)}\n")
        f.flush()
        run = subprocess.Popen(cmd, env=env, stdout=f, stderr=f, cwd=WORK, start_new_session=True)
        try:
            run.wait()
        except KeyboardInterrupt:  # harbor takes its containers down on SIGINT; the next start resumes the job
            print("stopping harbor and its containers", flush=True)
            run.send_signal(signal.SIGINT)
            run.wait()
            raise


def errors(job: Path) -> list[str | None]:
    """How each trial with a result ended; None is without an error."""
    results = [json.loads(f.read_text()) for f in job.glob("*/result.json")]
    return [(r.get("exception_info") or {}).get("exception_type") for r in results]


def unfinished(job: Path, n_tasks: int) -> int:
    return n_tasks - sum(e != "CancelledError" for e in errors(job))  # cancelled: cut by an interruption


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("eval", choices=QA + SWE + ("terminal-bench",))
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--concurrency", type=int, required=True)
    p.add_argument("--label", required=True, help="names the build and settings under test")
    p.add_argument("--proxy-port", type=int, help="default: --port + 10000 + the eval's place in the list")
    p.add_argument("--agent-timeout-multiplier", type=float, default=1.0, help="1.0 is the benchmark's own limit")
    p.add_argument("--rerun-errors", action="store_true")
    a = p.parse_args()
    # Both stop a run cleanly, also when it was started in the background, where bash has SIGINT ignored.
    signal.signal(signal.SIGINT, signal.default_int_handler)
    signal.signal(signal.SIGTERM, signal.default_int_handler)

    names = QA + SWE + ("terminal-bench",)
    server = f"http://127.0.0.1:{a.port}"
    served = get(f"{server}/v1/models")["data"][0]
    out = WORK / "results" / a.eval / a.label
    out.mkdir(parents=True, exist_ok=True)
    tasks = json.loads((HERE / "tasks.json").read_text())
    flags = {
        "eval": a.eval,
        "label": a.label,
        "sampling": SAMPLING | {"max_tokens": QA_MAX_TOKENS if a.eval in QA else AGENT_MAX_TOKENS},
        "grader": SAMPLING | {"reasoning_effort": "high", "max_tokens": 32_768},
        "agent_timeout_multiplier": a.agent_timeout_multiplier,
        "proxy_port": a.proxy_port or a.port + 10000 + names.index(a.eval),
        "concurrency": a.concurrency,
        "model": served["id"],
        "max_model_len": served["max_model_len"],
    }
    if a.eval not in QA:
        flags["agent_timeout_s"] = {
            f.parent.name: tomllib.loads(f.read_text())["agent"]["timeout_sec"] * a.agent_timeout_multiplier
            for f in sorted((WORK / "tasksets" / a.eval).glob("*/task.toml"))
        }
    # What may change between two starts of the same run without changing its result.
    free = ("concurrency", "proxy_port", "starts")
    path = out / "flags.json"
    old = json.loads(path.read_text()) if path.exists() else flags
    changed = {k: (old.get(k), v) for k, v in flags.items() if k not in free and old.get(k) != v}
    if changed:
        sys.exit(f"{out} was started with other flags, use another --label: {changed}")
    flags["proxy_port"] = old["proxy_port"]
    commit = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout
    try:
        version = get(f"{server}/version").get("version")
    except OSError:
        version = None
    start = {"at": time.strftime("%FT%TZ", time.gmtime()), "commit": commit.strip(), "vllm": version}
    flags["starts"] = old.get("starts", []) + [start | {"concurrency": a.concurrency, "argv": sys.argv[1:]}]
    path.write_text(json.dumps(flags, indent=2) + "\n")
    (out / "tasks.json").write_text(json.dumps(tasks[a.eval], indent=2) + "\n")

    proxy = subprocess.Popen(
        [str(PYTHON), str(HERE / "proxy.py"), server, served["id"], str(out / "replies.jsonl"), str(flags["proxy_port"])],
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        if proxy.stdout.readline().strip() != "ready":
            sys.exit("the reply-log proxy did not start (port in use?)")
        if a.eval in QA:
            import qa

            complete = qa.run(
                a.eval, f"http://127.0.0.1:{flags['proxy_port']}/v1", out, WORK / "data", tasks, flags
            )
        else:
            keep_slow_replies()
            job, n = out / "job", len(tasks[a.eval]["tasks"])
            if not (job / "config.json").exists():
                harbor(harbor_run(a.eval, out, flags, served["max_model_len"]), out / "harbor.log")
            else:
                drop = {"CancelledError"}
                if a.rerun_errors:
                    drop |= set(errors(job)) - {None, "AgentTimeoutError"}
                if len(drop) > 1 or unfinished(job, n):
                    cmd = [str(HARBOR), "job", "resume", "-y", "-p", str(job)]
                    harbor(cmd + [x for kind in sorted(drop) for x in ("-f", kind)], out / "harbor.log")
            complete = not unfinished(job, n)
            if complete and a.eval == "swe-bench-pro-short":
                regrade(out)
    finally:
        proxy.terminate()
        proxy.wait()
    for script in ("score.py", "scan.py"):
        subprocess.run([str(PYTHON), str(HERE / script), str(out)], check=True)
    sys.exit(0 if complete else f"not complete: run the same command again to continue ({out})")


def regrade(out: Path) -> None:
    """SWE-bench Pro V2's protocol: the score is the agent's diff graded on a clean image, not in its sandbox."""
    if (out / "regrade").exists():
        subprocess.run(["rm", "-r", str(out / "regrade")], check=True)
    cmd = [str(HARBOR), "run", "-y", "-q", "-p", str(WORK / "tasksets/swe-bench-pro-short"), "-o", str(out)]
    cmd += ["--job-name", "regrade", "-n", "2", "-a", "patch_replay:PatchReplayAgent", "-m", "replay"]
    harbor(cmd + ["--ak", f"source_job={out / 'job'}"], out / "harbor.log")


if __name__ == "__main__":
    if Path(sys.prefix) != WORK / "venvs/evals":
        os.execv(PYTHON, [str(PYTHON), str(Path(__file__).resolve()), *sys.argv[1:]])
    main()
