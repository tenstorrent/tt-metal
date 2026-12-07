#!/usr/bin/env python3
"""DeepSWE v1.1 runner: Pier + mini-swe-agent against our vLLM server, flags pinned (adapted from run B).

  python3 deepswe.py --tasks smoke --job NAME             # ofetch smoke task alone (run first)
  python3 deepswe.py --tasks short --job NAME -n 2        # deepswe-short: smoke + hard
  python3 deepswe.py --tasks ci4   --job NAME -n 4        # the 4-task CI set (MiMo's nightly list in tt-inference-server)
  python3 deepswe.py --tasks full  --job NAME -n 4        # all 113 tasks
  python3 deepswe.py --tasks full  --job NAME -n 4 --resume   # continue: finished trials are kept
  python3 deepswe.py --summarize JOBDIR                   # (re)write summary.json/md

Any python3; it calls W/venv-pier/bin/pier (W = /home/ubuntu/bringup/evals_ab, override with DEEPSWE_WORK).
Outputs: W/jobs/NAME/ (Pier job dir: per trial agent/mini-swe-agent.trajectory.json, verifier/reward.json,
result.json), flags.json, summary.json/.md; W/jobs/NAME.run/: pier.log, progress.log, calls.jsonl (per model call:
tokens, cached tokens, latency, hold/retry time, response id), metrics.jsonl (server /metrics every 30 s).

Setup (CARD_SETUP.md): Pier 0.3.1, mini-swe-agent 2.4.6, mini.yaml defaults with step_limit 0 / cost_limit 0,
Harbor timeouts from task.toml (agent 10800 s x --agent-timeout-multiplier, verifier 1800 s), no network in the
task containers (task.toml no-network; here no network at all, see below), thinking on (reasoning_effort, preserve_thinking via chat_template_kwargs),
T 1.0 / top_p 0.95 / top_k 20 / min_p 0 / presence 0 / repetition 1.0, no per-call max_tokens, bash tool calls.

Agent placement (pier_hostagent.py): this host's firewall blocks containers from reaching the host, so Pier's
in-container agent cannot reach the server through its squid proxy. mini-swe-agent 2.4.6 runs on the host (venv
W/venv-mswea) with Pier's exact CLI and configs and executes every action in the task container with docker exec;
the task container (Pier's agent-install image, same tools) has network_mode none. Route of model calls:
mini-swe-agent (host) -> llm_proxy.py on 127.0.0.1:PROXY_PORT (started here) -> --server (default
http://127.0.0.1:8000). The relay retries while the server restarts (--retry-window, default
30 min) and logs every call; see llm_proxy.py. Context exhaustion (HTTP 400) is passed through: a fail, as in B.

Resume (--resume): Pier keeps trials that have result.json and reruns the rest. Before resuming, trials that ended
in an infrastructure error (INFRA_EXC below: cancelled, environment start/build failures) are moved to
NAME.attic/ so they rerun; model outcomes (incl. agent timeout, context exhaustion, non-zero agent exit,
verifier timeout) are kept. -n may change on resume (orchestration only; rewritten in config.json/lock.json).
"""
import argparse
import json
import math
import os
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.request
from collections import defaultdict
from datetime import datetime

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.environ.get("DEEPSWE_WORK", "/home/ubuntu/bringup/evals_ab")
REPO = f"{WORK}/deep-swe-repo"
REPO_COMMIT = "0b9fabbb63b9104d678fe965e1632f2dd9eaa2ea"  # DeepSWE v1.1 + agent timeout 10800 s (2026-08-26)
PIER = f"{WORK}/venv-pier/bin/pier"
CARD = 61.8
# tt-inference-server reference_config/evals/eval_config.py DEEPSWE_TEST_WORKER_ENV (CI's DeepSWE EvalTask sets it as
# environment_env and verifier_env): docker's cpus quota leaves Node seeing every host core, so vitest/jest start ~60
# workers in a 2-CPU / 8 GB container and time out or get OOM-killed; report 2 cores and 1 worker.
_NODE_PRELOAD = 'import os from "node:os";import {syncBuiltinESMExports} from "node:module";os.availableParallelism=()=>2;syncBuiltinESMExports();'
DEEPSWE_TEST_WORKER_ENV = {
    "NODE_OPTIONS": "--import=data:text/javascript;base64,"
    + __import__("base64").b64encode(_NODE_PRELOAD.encode()).decode(),
    "VITEST_MAX_THREADS": "1",
    "VITEST_MIN_THREADS": "1",
    "VITEST_MAX_FORKS": "1",
    "VITEST_MIN_FORKS": "1",
    "VITEST_MAX_WORKERS": "1",
}
# exception types that say nothing about the model: the trial is rerun on --resume
INFRA_EXC = {
    "CancelledError",
    "EnvironmentStartTimeoutError",
    "EnvironmentBuildError",
    "AgentSetupTimeoutError",
    "AgentSetupError",
    "RuntimeError",  # docker compose build/up failures surface as RuntimeError in Pier 0.3.1
    "DockerComposeError",
}

MSWEA_YAML = """\
# mini-swe-agent config layered by Pier after its own `-c mini.yaml -c agent.cost_limit=0`
agent:
  step_limit: {step_limit}
  cost_limit: {cost_limit}
  wall_time_limit_seconds: {wall_time}
model:
  model_class: litellm
  model_kwargs:
    api_base: {base_url}
    api_key: EMPTY
    timeout: {call_timeout}
    num_retries: 0
    temperature: {temperature}
    top_p: {top_p}
    presence_penalty: {presence_penalty}
{max_tokens_line}    extra_body:
      top_k: {top_k}
      min_p: {min_p}
      repetition_penalty: {repetition_penalty}
      chat_template_kwargs:
        reasoning_effort: {reasoning_effort}
        preserve_thinking: {preserve_thinking}
"""


def task_list(which):
    short = json.load(open(os.path.join(HERE, "deepswe_short.json")))
    if which == "smoke":
        return [short["smoke"]["task"]]
    if which == "short":
        return [short["smoke"]["task"], short["hard"]["task"]]
    if which == "ci4":  # MiMo's CI_NIGHTLY DeepSWE set in tt-inference-server (one per language family)
        return short["ci4"]["tasks"]
    if which == "full":
        return None
    return which.split(",")


def wilson(k, n, z=1.96):
    if n == 0:
        return [float("nan")] * 2
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(max(0, 100 * (c - h)), 1), round(min(100, 100 * (c + h)), 1)]


def tomllang(task):
    import re

    p = os.path.join(REPO, "tasks", task, "task.toml")
    m = re.search(r'^language\s*=\s*"([^"]+)"', open(p).read(), re.M) if os.path.exists(p) else None
    return m.group(1) if m else "?"


def span(r, k):
    v = r.get(k) or {}
    try:
        a, b = v.get("started_at"), v.get("finished_at")
        return round(
            (
                datetime.fromisoformat(b.replace("Z", "+00:00")) - datetime.fromisoformat(a.replace("Z", "+00:00"))
            ).total_seconds(),
            1,
        )
    except Exception:
        return None


def exc_type(r, trial_dir):
    e = r.get("exception_info")
    exc = e.get("exception_type") if isinstance(e, dict) else None
    if not exc and os.path.exists(os.path.join(trial_dir, "exception.txt")):
        exc = open(os.path.join(trial_dir, "exception.txt")).read().strip().splitlines()[-1][:200]
    return exc


def trial_results(job):
    out = []
    for t in sorted(os.listdir(job)):
        rp = os.path.join(job, t, "result.json")
        if os.path.isfile(rp):
            out.append((t, json.load(open(rp))))
    return out


def summarize(job):
    trials = []
    for t, r in trial_results(job):
        vr = (r.get("verifier_result") or {}).get("rewards") or {}
        rew = None
        rj = os.path.join(job, t, "verifier", "reward.json")
        if os.path.exists(rj):
            rew = json.load(open(rj))
        task = (r.get("task_name") or t.rsplit("__", 1)[0]).split("/")[-1]
        exc = exc_type(r, os.path.join(job, t))
        ar = r.get("agent_result") or {}
        trials.append(
            {
                "trial": t,
                "task": task,
                "language": tomllang(task),
                "reward": vr.get("reward"),
                "f2p": (rew or {}).get("f2p"),
                "p2p": (rew or {}).get("p2p"),
                "exception": exc,
                "infra": exc in INFRA_EXC,
                "env_setup_s": span(r, "environment_setup"),
                "agent_setup_s": span(r, "agent_setup"),
                "agent_s": span(r, "agent_execution"),
                "verifier_s": span(r, "verifier"),
                "n_input_tokens": ar.get("n_input_tokens"),
                "n_output_tokens": ar.get("n_output_tokens"),
                "n_cache_tokens": ar.get("n_cache_tokens"),
            }
        )
    scored = [t for t in trials if not t["infra"]]
    n = len(scored)
    k = sum(1 for t in scored if t["reward"] == 1)
    by_lang = defaultdict(lambda: [0, 0])
    for t in scored:
        by_lang[t["language"]][0] += 1
        by_lang[t["language"]][1] += int(t["reward"] == 1)
    s = {
        "job": job,
        "n_trials": len(trials),
        "n_scored": n,
        "n_infra_excluded": len(trials) - n,
        "solved_raw": k,
        "score_raw": round(100 * k / n, 1) if n else None,
        "ci95": wilson(k, n),
        "card": CARD,
        "card_note": "DeepSWE v1.1 (HF card chart, no harness/effort given; community eval-results PR #47, unverified)",
        "exceptions": {e: sum(1 for t in trials if t["exception"] == e) for e in {t["exception"] for t in trials} if e},
        "by_language": {l: {"n": v[0], "solved": v[1], "ci95": wilson(v[1], v[0])} for l, v in sorted(by_lang.items())},
        "trials": trials,
        "note": "raw score over non-infrastructure trials (reward None = fail); audited score (fetched fixes = fail) from scan.py",
    }
    json.dump(s, open(os.path.join(job, "summary.json"), "w"), indent=1)
    L = [
        f"# DeepSWE {os.path.basename(job)}: raw {s['score_raw']}% ({k}/{n}, 95% CI {s['ci95'][0]}-{s['ci95'][1]}), card {CARD}",
        f"infrastructure-excluded: {len(trials) - n}",
        "",
        "| trial | lang | reward | f2p | p2p | env s | agent s | verifier s | out tok | exception |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for t in trials:
        L.append(
            f"| {t['trial']} | {t['language']} | {t['reward']} | {t['f2p']} | {t['p2p']} | {t['env_setup_s']} | {t['agent_s']} | "
            f"{t['verifier_s']} | {t['n_output_tokens']} | {t['exception'] or ''} |"
        )
    open(os.path.join(job, "summary.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L[:2]))
    return s


def prepare_resume(job, n_concurrent):
    attic = job + ".attic"
    for t, r in trial_results(job):
        exc = exc_type(r, os.path.join(job, t))
        if exc in INFRA_EXC:
            os.makedirs(attic, exist_ok=True)
            dst = os.path.join(attic, t)
            if os.path.exists(dst):
                dst += f".{int(time.time())}"
            shutil.move(os.path.join(job, t), dst)
            print(f"resume: {t} ({exc}) -> attic, will rerun", flush=True)
    for f in ("config.json", "lock.json"):
        p = os.path.join(job, f)
        if os.path.exists(p):
            d = json.load(open(p))
            if d.get("n_concurrent_trials") != n_concurrent:
                print(f"resume: {f} n_concurrent_trials {d.get('n_concurrent_trials')} -> {n_concurrent}", flush=True)
                d["n_concurrent_trials"] = n_concurrent
                json.dump(d, open(p, "w"), indent=4)


def wait_server(url, wait_s):
    t0 = time.time()
    while True:
        try:
            return json.load(urllib.request.urlopen(url.rstrip("/") + "/v1/models", timeout=10))
        except Exception as e:  # noqa: BLE001
            if time.time() - t0 > wait_s:
                sys.exit(f"server not reachable at {url} after {wait_s} s: {e}")
            time.sleep(10)


def progress_loop(job, rundir, n_total, stop):
    """Every 60 s: finished / solved / infra, running trials, tokens per s over the last 10 min (relay log)."""
    t_start = time.time()
    n0 = None
    while not stop.wait(60):
        try:
            res = trial_results(job) if os.path.isdir(job) else []
            done = [r for t, r in res if exc_type(r, os.path.join(job, t)) not in INFRA_EXC]
            n0 = len(done) if n0 is None else n0
            infra = len(res) - len(done)
            solved = sum(1 for r in done if ((r.get("verifier_result") or {}).get("rewards") or {}).get("reward") == 1)
            running = (
                [
                    d
                    for d in os.listdir(job)
                    if os.path.isdir(os.path.join(job, d))
                    and "__" in d
                    and not os.path.exists(os.path.join(job, d, "result.json"))
                ]
                if os.path.isdir(job)
                else []
            )
            now = time.time()
            out_tok = calls = cached = prompt = held = retries = 0
            cp = os.path.join(rundir, "calls.jsonl")
            if os.path.exists(cp):
                with open(cp) as f:
                    for line in f:
                        try:
                            c = json.loads(line)
                        except ValueError:
                            continue
                        if c.get("ts", 0) < now - 600:
                            continue
                        if c.get("event") == "retry":
                            retries += 1
                        if c.get("event") != "call":
                            continue
                        calls += 1
                        out_tok += c.get("completion_tokens") or 0
                        prompt += c.get("prompt_tokens") or 0
                        cached += c.get("cached_tokens") or 0
                        held += c.get("hold_s") or 0
            el = (now - t_start) / 3600
            rate = (len(done) - n0) / el if el > 0 else 0
            eta = (n_total - len(done)) / rate if rate > 0 and n_total else float("nan")
            line = (
                f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} done {len(done)}/{n_total} solved {solved} "
                f"infra {infra} running {len(running)} | last 10 min: {calls} calls, out {out_tok / 600:.1f} tok/s, "
                f"prompt {prompt} cached {100 * cached / prompt if prompt else 0:.0f}%, hold {held:.0f} s, "
                f"retries {retries} | {rate:.2f} trials/h this session, eta {eta:.1f} h"
            )
            with open(os.path.join(rundir, "progress.log"), "a") as f:
                f.write(line + "\n")
        except Exception as e:  # noqa: BLE001
            with open(os.path.join(rundir, "progress.log"), "a") as f:
                f.write(f"progress error {e}\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tasks", help="smoke | short | full | comma-separated task ids")
    ap.add_argument("--job", help="job name (dir under W/jobs)")
    ap.add_argument("--summarize")
    ap.add_argument("--server", default="http://127.0.0.1:8000", help="vLLM server as this host sees it")
    ap.add_argument("--server-wait", type=int, default=1800, help="s to wait for the server at start")
    ap.add_argument("--proxy-port", type=int, default=8100, help="llm_proxy port on 127.0.0.1")
    ap.add_argument(
        "--retry-window", type=int, default=1800, help="s the relay keeps retrying a call while the server is down"
    )
    ap.add_argument("--kv-budget", type=int, default=0, help="relay admission gate, tokens (0 = off; see llm_proxy.py)")
    ap.add_argument("--model", default=None, help="served model id (default: first id from /v1/models)")
    ap.add_argument("-n", "--n-concurrent", type=int, default=4)
    ap.add_argument("--attempts", type=int, default=1, help="rollouts per task (paper: ~4)")
    ap.add_argument("--reasoning-effort", choices=["max", "xhigh", "high", "low", "off"], default="high")
    ap.add_argument("--preserve-thinking", default="true", choices=["true", "false"])
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--min-p", type=float, default=0.0)
    ap.add_argument("--presence-penalty", type=float, default=0.0)
    ap.add_argument("--repetition-penalty", type=float, default=1.0)
    ap.add_argument(
        "--max-tokens", type=int, default=0, help="per-call cap; 0 = unset (server: max_model_len - prompt)"
    )
    ap.add_argument(
        "--call-timeout", type=int, default=14400, help="litellm per call; > agent timeout, so the relay governs"
    )
    ap.add_argument("--step-limit", type=int, default=0)
    ap.add_argument("--cost-limit", type=float, default=0)
    ap.add_argument(
        "--wall-time", type=int, default=0, help="mini-swe-agent wall limit; Harbor's agent timeout applies anyway"
    )
    ap.add_argument("--agent-timeout-multiplier", type=float, default=1.0)
    ap.add_argument("--mswea-version", default="2.4.6", help="mini-swe-agent installed in the task image")
    ap.add_argument("--extra", default="", help="extra pier args (quoted)")
    ap.add_argument(
        "--agent-mode",
        choices=["container", "host"],
        default="container",
        help="container: Pier's mini-swe-agent in the task container, model calls through Pier's squid allowlist to the "
        "relay on 172.17.0.1 (leaderboard / CI setup; needs container->host traffic). host: pier_hostagent (p06t04, "
        "whose firewall blocks container->host)",
    )
    ap.add_argument("--no-worker-env", action="store_true", help="omit CI's DEEPSWE_TEST_WORKER_ENV (node worker caps)")
    ap.add_argument("--resume", action="store_true", help="continue an existing job (same flags; -n may change)")
    args = ap.parse_args()
    if args.summarize:
        summarize(args.summarize)
        return
    if not (args.tasks and args.job):
        ap.error("--tasks and --job are required")
    job = os.path.join(WORK, "jobs", args.job)
    rundir = job + ".run"
    if os.path.exists(job) and not args.resume:
        sys.exit(f"{job} exists; use --resume to continue it, or pick a new --job")
    os.makedirs(rundir, exist_ok=True)
    head = subprocess.run(["git", "-C", REPO, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    if head != REPO_COMMIT:
        sys.exit(f"deep-swe repo at {head}, expected {REPO_COMMIT}")
    models = wait_server(args.server, args.server_wait)
    args.model = args.model or models["data"][0]["id"]
    relay_host = "172.17.0.1" if args.agent_mode == "container" else "127.0.0.1"
    base_url = f"http://{relay_host}:{args.proxy_port}/v1"
    cfg = MSWEA_YAML.format(
        step_limit=args.step_limit,
        cost_limit=args.cost_limit,
        wall_time=args.wall_time,
        base_url=base_url,
        temperature=args.temperature,
        top_p=args.top_p,
        presence_penalty=args.presence_penalty,
        top_k=args.top_k,
        min_p=args.min_p,
        repetition_penalty=args.repetition_penalty,
        call_timeout=args.call_timeout,
        reasoning_effort=args.reasoning_effort,
        preserve_thinking=args.preserve_thinking,
        max_tokens_line=(f"    max_tokens: {args.max_tokens}\n" if args.max_tokens else ""),
    )
    os.makedirs(os.path.join(WORK, "cfg"), exist_ok=True)
    cfg_path = os.path.join(WORK, "cfg", f"{args.job}.mswea.yaml")
    if args.resume and os.path.exists(cfg_path) and open(cfg_path).read() != cfg:
        sys.exit(f"--resume with different flags than {cfg_path}; start a new job")
    if args.resume and os.path.isdir(job):
        prepare_resume(job, args.n_concurrent)
    open(cfg_path, "w").write(cfg)
    proxy = subprocess.Popen(
        [
            sys.executable,
            os.path.join(HERE, "llm_proxy.py"),
            "--listen",
            f"{relay_host}:{args.proxy_port}",
            "--upstream",
            args.server,
            "--log",
            os.path.join(rundir, "calls.jsonl"),
            "--metrics-log",
            os.path.join(rundir, "metrics.jsonl"),
            "--tasks-dir",
            f"{REPO}/tasks",
            "--retry-window",
            str(args.retry_window),
            "--kv-budget",
            str(args.kv_budget),
        ],
        stdout=open(os.path.join(rundir, "proxy.out"), "a"),
        stderr=subprocess.STDOUT,
    )
    time.sleep(1.5)
    try:
        json.load(urllib.request.urlopen(base_url + "/models", timeout=30))
    except Exception as e:  # noqa: BLE001
        proxy.kill()
        sys.exit(f"relay not reachable at {base_url}: {e} (see {rundir}/proxy.out)")
    tasks = task_list(args.tasks)
    cmd = [
        PIER,
        "run",
        "-p",
        f"{REPO}/tasks",
        *(
            ["--agent", "mini-swe-agent"]
            if args.agent_mode == "container"
            else ["--agent-import-path", "pier_hostagent:HostMiniSweAgent"]
        ),
        "--model",
        f"hosted_vllm/{args.model}",
        "-o",
        os.path.join(WORK, "jobs"),
        "--job-name",
        args.job,
        "-n",
        str(args.n_concurrent),
        "-k",
        str(args.attempts),
        "--environment-import-path",
        "pier_ext:DockerEnvironmentLLMPort",
        "--ak",
        f"config_file={cfg_path}",
        "--ak",
        f"version={args.mswea_version}",
        "--agent-timeout-multiplier",
        str(args.agent_timeout_multiplier),
        "--no-delete",  # keep built agent/verifier images for later trials (--delete runs `compose down --rmi all`)
        "-q",
        "-y",
    ]
    for t in tasks or []:
        cmd += ["-i", t]
    if not args.no_worker_env:
        for k, v in DEEPSWE_TEST_WORKER_ENV.items():
            cmd += ["--ae", f"{k}={v}", "--ve", f"{k}={v}"]
    cmd += shlex.split(args.extra)
    env = dict(
        os.environ,
        PYTHONPATH=HERE,
        DOCKER_CONFIG=os.path.join(WORK, "docker-config"),
        PIER_LLM_PORTS=str(args.proxy_port),
        MSWEA_API_KEY="EMPTY",
        MSWEA_HOST_PYTHON=f"{WORK}/venv-mswea/bin/python",
        MSWEA_GLOBAL_CONFIG_DIR=f"{WORK}/mswea-global",
    )
    os.makedirs(env["DOCKER_CONFIG"], exist_ok=True)
    pv = subprocess.run(
        [f"{WORK}/venv-pier/bin/python", "-c", "import importlib.metadata as m;print(m.version('datacurve-pier'))"],
        capture_output=True,
        text=True,
    ).stdout.strip()
    flags = {k: v for k, v in vars(args).items() if k not in ("summarize",)}
    flags.update(
        {
            "tasks_resolved": tasks or "all 113",
            "deep_swe_commit": head,
            "pier_version": pv,
            "pier_cmd": cmd,
            "mswea_config": cfg,
            "base_url_in_containers": base_url,
            "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "server_models": models,
            "network": (
                "task.toml no-network; agent reaches only the relay via Pier's squid allowlist (pier_ext adds the port)"
                if args.agent_mode == "container"
                else "task.toml no-network: container network_mode none; mini-swe-agent on the host (pier_hostagent) docker-execs actions"
            ),
        }
    )
    json.dump(flags, open(os.path.join(rundir, f"flags.{int(time.time())}.json"), "w"), indent=1)
    print(" ".join(shlex.quote(c) for c in cmd), flush=True)
    n_total = len(tasks) * args.attempts if tasks else 113 * args.attempts
    stop = threading.Event()
    threading.Thread(target=progress_loop, args=(job, rundir, n_total, stop), daemon=True).start()
    t0 = time.time()
    p = subprocess.Popen(cmd, env=env, stdout=open(os.path.join(rundir, "pier.log"), "a"), stderr=subprocess.STDOUT)

    def on_sig(sig, _):
        p.send_signal(signal.SIGINT)  # Pier cancels running trials (CancelledError -> rerun on --resume)

    signal.signal(signal.SIGTERM, on_sig)
    signal.signal(signal.SIGINT, on_sig)
    rc = p.wait()
    stop.set()
    proxy.terminate()
    flags["pier_rc"] = rc
    flags["wall_s"] = round(time.time() - t0, 1)
    if os.path.isdir(job):
        json.dump(flags, open(os.path.join(job, "flags.json"), "w"), indent=1)
        summarize(job)


if __name__ == "__main__":
    main()
