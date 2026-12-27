# SPDX-License-Identifier: Apache-2.0
"""One command per eval, with every harness flag pinned and written next to the results.

  V=/home/ttuser/bringup-hy41-opus56/work/evals/venv/bin/python
  $V launch_eval.py gpqa10|gpqa|mmlu-pro|swe-short|swe|tb --run-name NAME [--upstream URL] [--concurrency N]
  $V launch_eval.py oracle-swe|oracle-tb --run-name NAME      # reference solutions, no model
  $V launch_eval.py summary --run-name NAME

The same --run-name resumes: only missing or infrastructure-failed items are run again. A resume with different
pinned settings is refused.
"""

import argparse
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx

import common as C
import proxy
import qa

MINI_SWE_AGENT_VERSION = "3.1.0"
DOCKER_HOST_IP = "172.17.0.1"  # docker0: reachable from task containers and from this host, not the LAN
TEMPERATURE, TOP_P = 0.9, 1.0  # the model card's; reasoning_effort stays the server's default (high)
DEFAULTS = {  # eval: (concurrency, max output tokens per request)
    "gpqa10": (10, 65536),
    "gpqa": (16, 65536),
    "mmlu-pro": (16, 65536),
    "swe-short": (2, 32768),
    "swe": (4, 32768),
    "tb": (4, 32768),
    "oracle-swe": (4, 32768),
    "oracle-tb": (4, 32768),
}
REQUEST_TIMEOUT_SEC = 6 * 3600  # one reply of the full cap at 3 tokens/s


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def free_port(host):
    with socket.socket() as s:
        s.bind((host, 0))
        return s.getsockname()[1]


def server_info(upstream):
    root = upstream.rstrip("/").removesuffix("/v1")
    info = {"upstream": upstream}
    info["models"] = httpx.get(root + "/v1/models", timeout=30).json()["data"]
    try:
        info["version"] = httpx.get(root + "/version", timeout=10).json()
    except Exception as e:
        info["version"] = repr(e)
    return info


def start_proxy(args, run_dir, cfg):
    port = args.port or free_port(DOCKER_HOST_IP)
    log = open(run_dir / "proxy.stderr", "a")
    p = subprocess.Popen(
        [sys.executable, str(C.EVALS / "proxy.py"), "--upstream", args.upstream, "--host", DOCKER_HOST_IP,
         "--port", str(port), "--log", str(run_dir / "proxy.jsonl.gz"), "--temperature", str(cfg["temperature"]),
         "--top-p", str(cfg["top_p"]), "--max-tokens", str(cfg["max_tokens"]), "--timeout", str(REQUEST_TIMEOUT_SEC)],
        stdout=log, stderr=log, start_new_session=True,  # stopped by us, after Harbor
    )
    url = f"http://{DOCKER_HOST_IP}:{port}/v1"
    for _ in range(100):
        time.sleep(0.2)
        if p.poll() is not None:
            break
        try:
            httpx.get(url + "/models", timeout=5).raise_for_status()
            return p, url
        except Exception:
            pass
    p.kill()
    sys.exit(f"proxy did not start, see {run_dir}/proxy.stderr")


def tasks_of(name, lists):
    if name in ("swe", "oracle-swe"):
        tasks = lists["swe"]["main"] + (lists["swe"]["short"] if name == "oracle-swe" else [])
        return "swe", tasks
    if name == "swe-short":
        return "swe", lists["swe"]["short"]
    return "tb", lists["tb"]["main"]


def pinned(args, lists, model):
    name = args.eval
    cfg = {
        "eval": name,
        "model": model,
        "temperature": TEMPERATURE,
        "top_p": TOP_P,
        "reasoning_effort": "server default (high); nothing sent that turns thinking off",
        "max_tokens": args.max_tokens,
        "seed": C.SEED,
        "revisions": C.REVISIONS,
    }
    if name in ("gpqa", "gpqa10", "mmlu-pro"):
        cfg["prompt"] = qa.MMLU_PROMPT if name == "mmlu-pro" else qa.GPQA_PROMPT
        cfg["shots"] = 0
        cfg["idle_timeout_sec"] = REQUEST_TIMEOUT_SEC
        cfg["items"] = lists["mmlu_pro" if name == "mmlu-pro" else name]
        return cfg
    kind, tasks = tasks_of(name, lists)
    for t in tasks:
        if C.dir_hash(C.DATASET_DIRS[kind] / t["id"]) != t["task_hash"]:
            sys.exit(f"task directory changed since the lists were drawn: {t['id']}")
    cfg.update(
        dataset=C.HARBOR_DATASETS[kind],
        tasks=[t["id"] for t in tasks],
        task_hashes={t["id"]: t["task_hash"] for t in tasks},
        litellm_in_task_containers="1.100.0" if kind == "swe" else None,
        harbor=subprocess.run([str(C.HARBOR), "--version"], capture_output=True, text=True).stdout.strip(),
        agent="oracle" if name.startswith("oracle") else f"mini-swe-agent {MINI_SWE_AGENT_VERSION}" if kind == "swe" else "terminus-2",
        agent_timeout_multiplier=args.timeout_multiplier,
        verifier_timeout_multiplier=2.0,
        step_limit=args.step_limit if kind == "swe" else None,
        context=args.context,
        network="open (the tasks' allow_internet = true); fetched fixes audited by scan.py",
    )
    if kind == "swe":
        cfg["compact_at"] = round(1 - args.max_tokens / args.context - 0.05, 3)
        cfg["grader"] = "scaleapi/SWE-bench_Pro-os swe_bench_pro_eval.py --use_local_docker, fresh container"
        cfg["grader_commit"] = subprocess.run(["git", "-C", str(C.PRO_OS), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    return cfg


def agent_config(cfg, kind, url):
    if cfg["agent"] == "oracle":
        return {"name": "oracle"}
    model = "openai/" + cfg["model"]
    env = {"OPENAI_API_KEY": "EMPTY", "OPENAI_API_BASE": url, "OPENAI_BASE_URL": url}
    model_kwargs = {"temperature": cfg["temperature"], "top_p": cfg["top_p"], "timeout": REQUEST_TIMEOUT_SEC, "drop_params": True}
    if kind == "swe":
        return {
            "import_path": "harbor_agents:PatchMiniSweAgent",
            "model_name": model,
            "env": env,
            "kwargs": {
                "version": MINI_SWE_AGENT_VERSION,
                "max_tokens": cfg["max_tokens"],
                "config": {
                    # mini-swe-agent replaces old turns by a model-written summary before prompt + output cap
                    # would pass the context window (the server refuses such a request).
                    "agent": {"step_limit": cfg["step_limit"], "cost_limit": 0, "context": {"context_class": "compact", "threshold": cfg["compact_at"]}},
                    "model": {"model_kwargs": model_kwargs, "cost_tracking": "ignore_errors", "context_window": cfg["context"]},
                },
            },
        }
    return {
        "name": "terminus-2",
        "model_name": model,
        "env": env,
        "kwargs": {
            "api_base": url,
            "temperature": cfg["temperature"],
            "model_info": {"max_input_tokens": cfg["context"], "max_output_tokens": cfg["max_tokens"], "input_cost_per_token": 0, "output_cost_per_token": 0},
            "proactive_summarization_threshold": cfg["max_tokens"] + 2000,  # free tokens left when it summarizes
            "llm_call_kwargs": {"max_tokens": cfg["max_tokens"], "top_p": cfg["top_p"], "timeout": REQUEST_TIMEOUT_SEC},
        },
    }


def trials(run_dir):
    """Every Harbor trial of the run, oldest first."""
    out = []
    for f in sorted(run_dir.glob("jobs/*/*/result.json"), key=lambda f: f.stat().st_mtime):
        r = json.loads(f.read_text())
        if not r.get("finished_at"):
            continue
        out.append(
            {
                "task": Path(r["config"]["task"]["path"]).name,
                "trial": r["trial_name"],
                "dir": f.parent,
                "reward": ((r.get("verifier_result") or {}).get("rewards") or {}).get("reward"),
                "exception": (r.get("exception_info") or {}).get("exception_type"),
                "agent_started": bool((r.get("agent_execution") or {}).get("started_at")),
                "started": r.get("started_at"),
                "finished": r.get("finished_at"),
            }
        )
    return out


def replies_by_task(run_dir, kind, tasks):
    """Proxy records of each task, joined by the task instruction in the first user message."""
    keys = {t: (C.DATASET_DIRS[kind] / t / "instruction.md").read_text().strip()[:400] for t in tasks}
    out = {t: [] for t in tasks}
    for r in proxy.read_log(run_dir / "proxy.jsonl.gz"):
        for t, key in keys.items():
            if key in r["first_user"]:
                t0 = datetime.fromtimestamp(r["t"], timezone.utc).isoformat()
                out[t].append({"at": t0, "status": r["status"], "usage": (r.get("reply") or {}).get("usage")})
                break
    return out


def graded(run_dir, cfg, kind):
    """{task: trial} of the latest attempt that counts. An attempt that failed for the infrastructure is not one."""
    out, infra = {}, {}
    replies = None if cfg["agent"] == "oracle" else replies_by_task(run_dir, kind, cfg["tasks"])
    for t in trials(run_dir):
        reason = None
        if replies is None:
            if t["reward"] is None:
                reason = t["exception"] or "no verdict"
        else:
            start = t["started"].replace("Z", "+00:00")[:19]
            end = t["finished"].replace("Z", "+00:00")[:19]
            mine = [r for r in replies[t["task"]] if start <= r["at"][:19] <= end]
            answered = sum(r["status"] == 200 for r in mine)
            server_errors = sum(r["status"] >= 500 for r in mine)
            if not t["agent_started"] or not answered:
                reason = t["exception"] or "the model never replied"
            elif t["exception"] not in (None, "AgentTimeoutError") and server_errors:
                reason = f"{t['exception']} with {server_errors} server errors"
            elif kind == "tb" and t["reward"] is None and t["exception"] in (None, "VerifierTimeoutError"):
                reason = t["exception"] or "no verdict"
            t["requests"], t["server_errors"] = len(mine), server_errors
        if reason:
            infra[t["task"]] = reason
        else:
            out[t["task"]] = t
            infra.pop(t["task"], None)
    return out, infra


def official_grade(run_dir, patches, out_name):
    """Grade patches with the official SWE-bench Pro evaluator. patches: [(task, prefix, patch text)]."""
    out = run_dir / out_name
    out.mkdir(parents=True, exist_ok=True)
    C.write_json(out / "patches.json", [{"instance_id": t, "prefix": p, "patch": d} for t, p, d in patches])
    subprocess.run(
        [sys.executable, "swe_bench_pro_eval.py", "--raw_sample_path", str(C.DATA / "swe_pro_v1.jsonl"),
         "--patch_path", str(out / "patches.json"), "--output_dir", str(out), "--dockerhub_username", "jefzda",
         "--scripts_dir", "run_scripts", "--use_local_docker", "--num_workers", "1"],  # one at a time: some tests are timing-sensitive
        cwd=C.PRO_OS, check=True,
    )
    return json.loads((out / "eval_results.json").read_text())


def run_harbor(args, run_dir, cfg, url):
    kind = tasks_of(args.eval, C.load_json(C.TASKLISTS))[0]
    done, _ = graded(run_dir, cfg, kind)
    todo = [t for t in cfg["tasks"] if t not in done][: args.limit]
    print(f"{args.eval}: {len(done)} graded, {len(todo)} to run, concurrency {args.concurrency}", flush=True)
    if todo:
        n = 1 + len(list(run_dir.glob("job*.json")))
        job = {
            "job_name": f"job{n}",
            "jobs_dir": str(run_dir / "jobs"),
            "n_concurrent_trials": args.concurrency,
            "agent_timeout_multiplier": cfg["agent_timeout_multiplier"],
            "verifier_timeout_multiplier": cfg["verifier_timeout_multiplier"],
            "agent_setup_timeout_multiplier": 3.0,
            "environment_build_timeout_multiplier": 3.0,
            "retry": {"max_retries": 0},
            "environment": {"type": "docker", "delete": True},
            "agents": [agent_config(cfg, kind, url)],
            "datasets": [{"path": str(C.DATASET_DIRS[kind]), "task_names": todo}],
        }
        C.write_json(run_dir / f"job{n}.json", job)
        env = dict(os.environ, PYTHONPATH=str(C.EVALS), OPENAI_API_KEY="EMPTY", PYTHONDONTWRITEBYTECODE="1")
        job_proc = subprocess.Popen([str(C.HARBOR), "run", "-c", str(run_dir / f"job{n}.json"), "-y"], env=env)
        try:
            job_proc.wait()
        finally:  # stopped from outside: let Harbor cancel its trials and remove its containers
            if job_proc.poll() is None:
                job_proc.send_signal(signal.SIGINT)
                job_proc.wait(timeout=180)


def summarize_harbor(run_dir, cfg):
    kind = "tb" if cfg["dataset"] == C.HARBOR_DATASETS["tb"] else "swe"
    lists = C.load_json(C.TASKLISTS)
    meta = {t["id"]: t for part in (lists[kind]["main"], lists[kind].get("short", [])) for t in part}
    done, infra = graded(run_dir, cfg, kind)
    oracle = cfg["agent"] == "oracle"
    official = {}
    if kind == "swe" and done:
        if oracle:
            gold = {r["instance_id"]: r["patch"] for r in C.read_jsonl(C.DATA / "swe_pro_v1.jsonl")}
            patches = [(t, "gold", gold[t]) for t in done]
        else:
            patches = []
            for t, trial in done.items():
                f = trial["dir"] / "agent" / "model.patch"
                patches.append((t, trial["trial"], f.read_text(errors="replace") if f.exists() else ""))
        official = official_grade(run_dir, patches, "official")
    audit = {}
    if not oracle and done:
        import scan

        audit = scan.fetch_audit(run_dir, {t: v["dir"] for t, v in done.items()})
    rows = []
    for t in cfg["tasks"]:
        trial = done.get(t)
        row = {"task": t, "graded": bool(trial), "infrastructure": infra.get(t)}
        if trial:
            row.update(harbor_reward=trial["reward"], exception=trial["exception"], trial=trial["trial"])
            row["passed"] = bool(official.get(t)) if kind == "swe" else trial["reward"] == 1
            if kind == "swe":
                row["harbor_disagrees"] = trial["reward"] is not None and (trial["reward"] == 1) != row["passed"]
            row["fetch_flags"] = audit.get(t, [])
        rows.append(row)
    scored = [r for r in rows if r["graded"]]
    k = sum(r["passed"] for r in scored)
    audited = sum(r["passed"] and not r["fetch_flags"] for r in scored)
    summary = {
        "eval": cfg["eval"],
        "complete": len(scored) == len(rows),
        "of": len(rows),
        "score_raw": C.fmt_score(k, len(scored)),
        "score_audited": C.fmt_score(audited, len(scored)),
        "score_of_all": {"raw": C.fmt_score(k, len(rows)), "audited": C.fmt_score(audited, len(rows))},  # not graded = not solved
        "passed": k,
        "passed_audited": audited,
        "tasks": rows,
    }
    keys = ("difficulty", "category") if kind == "tb" else ("language", "repo", "role")
    for key in keys:
        groups = {}
        for r in scored:
            if key in meta[r["task"]]:
                groups.setdefault(meta[r["task"]][key], []).append(r["passed"])
        if groups:
            summary["by_" + key] = {g: C.fmt_score(sum(v), len(v)) for g, v in sorted(groups.items())}
    return summary


def summarize(run_dir):
    cfg = C.load_json(run_dir / "config.json")
    if "items" in cfg:
        lists = {("mmlu_pro" if cfg["eval"] == "mmlu-pro" else cfg["eval"]): cfg["items"]}
        summary = qa.summarize(cfg["eval"], lists, run_dir)
    else:
        summary = summarize_harbor(run_dir, cfg)
    log = list(proxy.read_log(run_dir / "proxy.jsonl.gz"))
    usage = [(r.get("reply") or {}).get("usage") or {} for r in log]
    summary["requests"] = len(log)
    summary["request_errors"] = sum(r["status"] != 200 for r in log)
    summary["prompt_tokens"] = sum(u.get("prompt_tokens", 0) for u in usage)
    summary["completion_tokens"] = sum(u.get("completion_tokens", 0) for u in usage)
    summary["pin_violations"] = sum(any(isinstance(v, dict) and v.get("violation") for v in r["pinned"].values()) for r in log)
    C.write_json(run_dir / "summary.json", summary)
    print(json.dumps({k: v for k, v in summary.items() if k != "tasks"}, indent=1))
    for r in summary.get("tasks", []):
        verdict = ("PASS" if r["passed"] else "fail") if r["graded"] else f"NOT GRADED ({r['infrastructure']})"
        notes = f" exception={r['exception']}" if r.get("exception") else ""
        notes += f" fetch_flags={len(r['fetch_flags'])}" if r.get("fetch_flags") else ""
        notes += " HARBOR DISAGREES" if r.get("harbor_disagrees") else ""
        print(f"  {verdict:5} {r['task'][:90]}{notes}")
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("eval", choices=[*DEFAULTS, "summary"])
    p.add_argument("--run-name", required=True)
    p.add_argument("--upstream", default="http://127.0.0.1:8000/v1")
    p.add_argument("--model", help="served model id (default: the first of /v1/models)")
    p.add_argument("--port", type=int, help="recording proxy's port on 172.17.0.1 (default: any free one)")
    p.add_argument("--concurrency", type=int, help="requests (QA) or task containers (agents) at once")
    p.add_argument("--max-tokens", type=int, help="output cap per request")
    p.add_argument("--context", type=int, default=131072, help="context window the agents are told about")
    p.add_argument("--timeout-multiplier", type=float, default=3.0, help="times the benchmark's agent wall-time limit")
    p.add_argument("--step-limit", type=int, default=250, help="SWE-bench Pro: agent steps (model calls)")
    p.add_argument("--limit", type=int, help="run at most N of the missing items (smoke test)")
    p.add_argument("--server-config", help="file with the server's command line and settings, copied into the run")
    args = p.parse_args()
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))  # so that the proxy and Harbor are stopped too
    run_dir = C.RESULTS / args.run_name
    if args.eval == "summary":
        summarize(run_dir)
        return
    default_concurrency, default_cap = DEFAULTS[args.eval]
    args.concurrency = args.concurrency or default_concurrency
    args.max_tokens = args.max_tokens or default_cap
    lists = C.load_json(C.TASKLISTS)
    run_dir.mkdir(parents=True, exist_ok=True)
    oracle = args.eval.startswith("oracle")
    info = None if oracle else server_info(args.upstream)
    model = None if oracle else args.model or info["models"][0]["id"]
    cfg = pinned(args, lists, model)
    old = C.load_json(run_dir / "config.json")
    if old is not None:
        diff = sorted(k for k in set(old) | set(cfg) if old.get(k) != json.loads(json.dumps(cfg)).get(k))
        if diff:
            sys.exit(f"run {args.run_name} was started with other settings ({', '.join(diff)}): use a new --run-name")
    else:
        C.write_json(run_dir / "config.json", cfg)
    if args.server_config:
        shutil.copy(args.server_config, run_dir / "server_config.txt")
    invocation = {"start": now(), "argv": sys.argv[1:], "git": C.git_commit(), "concurrency": args.concurrency, "server": info}
    with open(run_dir / "invocations.jsonl", "a") as f:
        f.write(json.dumps(invocation) + "\n")
    proc, url = (None, None) if oracle else start_proxy(args, run_dir, cfg)
    t0 = time.time()
    try:
        if "items" in cfg:
            import asyncio

            asyncio.run(qa.run(args.eval, lists, url, model, run_dir, cfg, args.concurrency, args.limit))
        else:
            run_harbor(args, run_dir, cfg, url)
    finally:
        if proc:
            proc.terminate()
            proc.wait(timeout=30)
        with open(run_dir / "invocations.jsonl", "a") as f:
            f.write(json.dumps({"end": now(), "wall_sec": round(time.time() - t0)}) + "\n")
    summarize(run_dir)


if __name__ == "__main__":
    main()
