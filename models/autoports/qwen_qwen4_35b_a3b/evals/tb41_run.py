#!/usr/bin/env python3
"""Terminal-Bench 4.1 runner (card: 21.2, cited from Artificial Analysis) against an OpenAI-compatible server.

Harness: Harbor (pinned 0.30.0) + its built-in `mini-swe-agent` agent (pinned 2.4.6), the harness Artificial Analysis
states for TB 4.1 ("mini-swe-agent harness, max 500 agent steps, task timeouts and resources as upstream, no compaction,
pass@1 averaged over 3 repeats, a task passes only if every test passes"). Tasks: harbor-framework/terminal-bench tag
v4.1.0 (commit 4070d6ce), cloned to --repo. One Docker environment per trial built from the task's own Dockerfile;
the agent runs inside it and calls the model server; the verifier runs in a separate container; reward 1 = pass.

  prep      write tb41_tasks.json: the 66 tasks, GPU tasks marked, the fixed seeded order of the CPU tasks
  run       harbor run with the card sampling                                              (needs a server)
  oracle    harbor run --agent oracle (reference solutions, no model) on a task list: proves images + verifiers
  score     score a harbor job dir: pass rate + 95% Wilson interval, per-task table, infra errors, tokens; writes
            <job>/summary.txt, <job>/results.json and <job>/replies.jsonl (every model request/response, from the
            mini-swe-agent trajectories)
  selftest  offline check of the score path on a synthetic job dir (no docker, no server)

Lists (--eval): tb41-4h = the first 12 tasks of the seeded CPU order; tb41-cpu63 = all 63 CPU tasks (seeded order);
tb41-66 = all 66 (the 3 GPU tasks cannot run on this host: they are scored as failures in the 66-task score).
Telemetry: HARBOR_TELEMETRY=0 is forced (harbor otherwise posts usage events to posthog).
"""
import argparse
import collections
import json
import os
import random
import shlex
import subprocess
import sys
import tempfile
import time
import tomllib
from datetime import datetime, timezone
from pathlib import Path

import common as C

CACHE = Path("/home/vkovacevic/bringup-qwen4-p300/cache/evals/terminal_bench_4_1")
REPO_DEFAULT = CACHE / "repo"
HARBOR_DEFAULT = CACHE / "venv/bin/harbor"
TASKS_JSON = C.EVALS_DIR / "tb41_tasks.json"
TAG, COMMIT = "v4.1.0", "4070d6cef56a7d20cb5dc98d5e10ada88a6b9440"
HARBOR_VERSION, MSWEA_VERSION = "0.30.0", "2.4.6"
SEED = 20261219
N_4H = 12
STEP_LIMIT = 500  # Artificial Analysis: "Maximum agent steps are limited to 500"


# ---------------------------------------------------------------- task list
def prep(args):
    repo = Path(args.repo)
    head = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    if head != COMMIT:
        sys.exit(f"{repo} is at {head}, expected {TAG} = {COMMIT}")
    rows = []
    for d in sorted((repo / "tasks").iterdir()):
        f = d / "task.toml"
        if not f.exists():
            continue
        t = tomllib.load(open(f, "rb"))
        e, a, v = t.get("environment", {}), t.get("agent", {}), t.get("verifier", {})
        rows.append(
            dict(
                name=d.name,
                category=t.get("metadata", {}).get("category"),
                expert_hours=t.get("metadata", {}).get("expert_time_estimate_hours"),
                gpus=e.get("gpus") or 0,
                cpus=e.get("cpus"),
                memory_mb=e.get("memory_mb"),
                agent_timeout_sec=a.get("timeout_sec"),
                verifier_timeout_sec=v.get("timeout_sec"),
            )
        )
    cpu = sorted(r["name"] for r in rows if not r["gpus"])
    order = list(cpu)
    random.Random(SEED).shuffle(order)
    spec = dict(
        source=f"github.com/harbor-framework/terminal-bench tag {TAG} commit {COMMIT}",
        harbor=HARBOR_VERSION,
        mini_swe_agent=MSWEA_VERSION,
        seed=SEED,
        how="CPU tasks sorted by name, then random.Random(seed).shuffle; a run takes a prefix of this order",
        n_tasks=len(rows),
        gpu_tasks=sorted(r["name"] for r in rows if r["gpus"]),
        cpu_order=order,
        lists={"tb41-4h": order[:N_4H], "tb41-cpu63": order, "tb41-66": sorted(r["name"] for r in rows)},
        tasks=rows,
    )
    TASKS_JSON.write_text(json.dumps(spec, indent=1) + "\n")
    print(f"wrote {TASKS_JSON}: {len(rows)} tasks, {len(spec['gpu_tasks'])} GPU, tb41-4h = {order[:N_4H]}")


def task_list(args):
    spec = json.load(open(TASKS_JSON))
    if args.tasks:
        names = args.tasks.split(",")
        known = {t["name"] for t in spec["tasks"]}
        bad = [n for n in names if n not in known]
        if bad:
            sys.exit(f"unknown tasks {bad}")
        return spec, names
    return spec, spec["lists"][args.eval]


# ---------------------------------------------------------------- run
def mswea_config(args):
    """mini-swe-agent config layered by harbor over the packaged `mini` config (system/instance templates unchanged)."""
    extra = dict(
        top_k=args.top_k,
        min_p=args.min_p,
        repetition_penalty=args.repetition_penalty,
        chat_template_kwargs=dict(
            C.CARD_CHAT_TEMPLATE_KWARGS,
            reasoning_effort=args.reasoning_effort,
            preserve_thinking=not args.no_preserve_thinking,
        ),
    )
    if args.extra_body:
        extra.update(json.loads(args.extra_body))
    mk = dict(
        api_base=args.base_url,
        api_key=args.api_key or "EMPTY",
        temperature=args.temperature,
        top_p=args.top_p,
        presence_penalty=args.presence_penalty,
        extra_body=extra,
        drop_params=False,
    )
    if args.max_tokens:  # default 0 = omitted: vLLM then allows what is left of the context (no clamp retry in litellm)
        mk["max_tokens"] = args.max_tokens
    return {
        "agent": {"step_limit": args.step_limit, "cost_limit": 0},
        "model": {"model_name": "hosted_vllm/" + args.model, "model_kwargs": mk, "cost_tracking": "ignore_errors"},
    }


COMPOSE_OVERLAY = """services:
  main:
    extra_hosts:
      - "host.docker.internal:host-gateway"
"""


def harbor_cmd(args, names, out, job, agent="mini-swe-agent", cfg_path=None, overlay=None):
    cmd = [str(args.harbor), "run", "-p", str(Path(args.repo) / "tasks")]
    for n in names:
        cmd += ["-i", n]
    cmd += ["--agent", agent, "-o", str(out), "--job-name", job, "-n", str(args.concurrency), "-y", "-q"]
    cmd += ["-k", str(getattr(args, "repeats", 1))]
    if agent == "mini-swe-agent":
        cmd += [
            "--model",
            "hosted_vllm/" + args.model,
            "--ak",
            f"version={MSWEA_VERSION}",
            "--ak",
            f"config_file={cfg_path}",
        ]
        cmd += ["--ae", "HOSTED_VLLM_API_KEY=" + (args.api_key or "EMPTY"), "--extra-docker-compose", str(overlay)]
        if args.agent_timeout_mult != 1.0:
            cmd += ["--agent-timeout-multiplier", str(args.agent_timeout_mult)]
    return cmd


def check_url(args):
    """/v1/models as the host sees it (the agent sees --base-url from inside the container)."""
    return args.check_url or args.base_url.replace("host.docker.internal", "127.0.0.1")


def run(args):
    import yaml

    spec, names = task_list(args)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if not args.print_only:
        C.check_server(check_url(args), args.model, args.api_key)
    cfg = mswea_config(args)
    cfg_path = out / "mswea_config.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    overlay = out / "compose_host_gateway.yaml"
    overlay.write_text(COMPOSE_OVERLAY)
    cmd = harbor_cmd(args, names, out, args.job_name, cfg_path=cfg_path, overlay=overlay)
    meta = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items() if k not in ("api_key", "func")}
    meta.update(started_utc=datetime.now(timezone.utc).isoformat(), tasks=names, harbor_cmd=cmd)
    (out / f"config.{int(time.time())}.json").write_text(json.dumps(meta, indent=1))
    print(
        f"{len(names)} tasks x {args.repeats} repeats, concurrency {args.concurrency}\n" + shlex.join(cmd), flush=True
    )
    if args.print_only:
        return
    env = dict(os.environ, HARBOR_TELEMETRY="0", HOSTED_VLLM_API_KEY=args.api_key or "EMPTY")
    rc = subprocess.run(cmd, env=env).returncode
    print(f"harbor exit {rc}")
    score_dir(out / args.job_name, spec, names)


def oracle(args):
    spec, names = task_list(args)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    args.repeats = 1
    cmd = harbor_cmd(args, names, out, args.job_name, agent="oracle")
    print(shlex.join(cmd), flush=True)
    subprocess.run(cmd, env=dict(os.environ, HARBOR_TELEMETRY="0"))
    score_dir(out / args.job_name, spec, names)


# ---------------------------------------------------------------- score
AGENT_LIMIT_EXC = {"AgentTimeoutError", "LimitsExceeded"}  # the agent's own limits: a fail, as AA counts them


def trial_rows(job):
    rows = []
    for f in sorted(Path(job).glob("*/result.json")):
        r = json.load(open(f))
        vr = (r.get("verifier_result") or {}).get("rewards") or {}
        ex = (r.get("exception_info") or {}).get("exception_type")
        ar = r.get("agent_result") or {}
        reward = vr.get("reward")
        if reward is not None:
            status = "pass" if float(reward) >= 1.0 else "fail"
        elif ex in AGENT_LIMIT_EXC or (ex and "Timeout" in ex and "Verifier" not in ex and "Build" not in ex):
            status = "fail"  # agent limit hit and nothing verified
        elif ex and "Verifier" in ex:
            status = "fail"  # AA: a verifier that exceeds its timeout counts as a failure
        else:
            status = "infra"  # environment build / agent install / harness error: not the model's
        rows.append(
            dict(
                trial=f.parent.name,
                task=r["task_name"].split("/")[-1],
                reward=reward,
                status=status,
                exception=ex,
                exception_message=((r.get("exception_info") or {}).get("exception_message") or "")[:300],
                n_input_tokens=ar.get("n_input_tokens"),
                n_output_tokens=ar.get("n_output_tokens"),
                n_cache_tokens=ar.get("n_cache_tokens"),
                agent_seconds=_secs(r.get("agent_execution")),
            )
        )
    return rows


def _secs(t):
    if not t or not t.get("started_at") or not t.get("finished_at"):
        return None
    a, b = (datetime.fromisoformat(t[k].replace("Z", "+00:00")) for k in ("started_at", "finished_at"))
    return round((b - a).total_seconds(), 1)


def collect_replies(job):
    """One jsonl line per model call, from each trial's mini-swe-agent trajectory (messages + raw response)."""
    n = 0
    with open(Path(job) / "replies.jsonl", "w") as fo:
        for tf in sorted(Path(job).glob("*/agent/mini-swe-agent.trajectory.json")):
            try:
                traj = json.load(open(tf))
            except Exception:  # noqa: BLE001
                continue
            msgs = traj.get("messages") or []
            for i, m in enumerate(msgs):
                if m.get("role") != "assistant":
                    continue
                resp = (m.get("extra") or {}).get("response")
                fo.write(
                    json.dumps(
                        dict(
                            trial=tf.parent.parent.name,
                            turn=i,
                            message={k: v for k, v in m.items() if k != "extra"},
                            response=resp,
                        ),
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                n += 1
    return n


def score_dir(job, spec, names=None):
    job = Path(job)
    rows = trial_rows(job)
    gpu = set(spec["gpu_tasks"])
    lines = [f"Terminal-Bench 4.1 ({spec['source']}) | job {job}"]
    k = sum(r["status"] == "pass" for r in rows)
    n_inf = sum(r["status"] == "infra" for r in rows)
    n = len(rows)
    lines.append(f"pass@1 over trials, infra errors counted as failures (as AA counts errors): {C.fmt_score(k, n)}")
    if n_inf:
        lines.append(f"pass@1 without {n_inf} infra-error trials: {C.fmt_score(k, n - n_inf)}")
    tasks = sorted({r["task"] for r in rows})
    per_task = {t: [r for r in rows if r["task"] == t] for t in tasks}
    mean_task = sum(sum(r["status"] == "pass" for r in v) / len(v) for v in per_task.values()) / max(1, len(per_task))
    lines.append(
        f"mean per-task pass rate (AA's statistic: repeats averaged per task): {100*mean_task:.1f}% over {len(tasks)} tasks"
    )
    if names is not None:
        missing = [t for t in names if t not in per_task]
        if missing:
            lines.append(f"tasks with no finished trial: {missing}")
    n_gpu_not_run = len([t for t in gpu if t not in per_task])
    if n_gpu_not_run and len(tasks) + n_gpu_not_run == spec["n_tasks"]:
        lines.append(
            f"66-task score with the {n_gpu_not_run} GPU tasks scored 0: {100*mean_task*len(tasks)/spec['n_tasks']:.1f}%"
        )
    lines.append(
        f"status counts: {dict(collections.Counter(r['status'] for r in rows))}; exceptions: {dict(collections.Counter(r['exception'] for r in rows if r['exception']))}"
    )
    out_toks = sorted(r["n_output_tokens"] for r in rows if r["n_output_tokens"])
    if out_toks:
        lines.append(
            f"output tokens per trial: median {out_toks[len(out_toks)//2]}, max {out_toks[-1]}, total {sum(out_toks)}"
        )
    secs = sorted(r["agent_seconds"] for r in rows if r["agent_seconds"])
    if secs:
        lines.append(f"agent seconds per trial: median {secs[len(secs)//2]}, max {secs[-1]}")
    lines.append(
        "per task: "
        + "; ".join(
            f"{t} {sum(r['status']=='pass' for r in v)}/{len(v)}"
            + ("(infra)" if any(r["status"] == "infra" for r in v) else "")
            for t, v in per_task.items()
        )
    )
    nrep = collect_replies(job)
    lines.append(f"model calls logged to {job/'replies.jsonl'}: {nrep}")
    summ = "\n".join(lines)
    (job / "results.json").write_text(json.dumps(rows, indent=1))
    (job / "summary.txt").write_text(summ + "\n")
    print(summ)
    return rows


def score(args):
    spec = json.load(open(TASKS_JSON))
    score_dir(args.job, spec)


def selftest(args):
    """Synthetic job dir: pass, fail, agent timeout, verifier timeout, build error. No docker, no server."""
    spec = json.load(open(TASKS_JSON))
    td = Path(tempfile.mkdtemp(prefix="tb41_selftest_", dir=args.scratch))
    t0, t1 = "2026-12-19T10:00:00", "2026-12-19T10:30:00"
    cases = [
        ("a", {"reward": 1.0}, None, "pass"),
        ("b", {"reward": 0.0}, None, "fail"),
        ("c", None, "AgentTimeoutError", "fail"),
        ("d", None, "VerifierTimeoutError", "fail"),
        ("e", None, "EnvironmentBuildError", "infra"),
    ]
    for i, (t, rew, ex, _) in enumerate(cases):
        d = td / f"{t}__x{i}"
        (d / "agent").mkdir(parents=True)
        r = dict(
            task_name=f"terminal-bench/{t}",
            verifier_result={"rewards": rew} if rew is not None else None,
            exception_info=dict(exception_type=ex, exception_message="m") if ex else None,
            agent_result=dict(n_input_tokens=1000, n_output_tokens=100 * (i + 1), n_cache_tokens=500),
            agent_execution=dict(started_at=t0, finished_at=t1),
        )
        (d / "result.json").write_text(json.dumps(r))
        traj = dict(
            messages=[
                {"role": "system", "content": "s"},
                {"role": "user", "content": "u"},
                {"role": "assistant", "content": "x", "reasoning_content": "r", "extra": {"response": {"id": "1"}}},
            ]
        )
        (d / "agent" / "mini-swe-agent.trajectory.json").write_text(json.dumps(traj))
    rows = score_dir(td, spec, names=[c[0] for c in cases])
    got = {r["task"]: r["status"] for r in rows}
    want = {c[0]: c[3] for c in cases}
    assert got == want, (got, want)
    assert sum(1 for _ in open(td / "replies.jsonl")) == len(cases)
    # the run path: config + harbor command built, nothing executed
    ns = argparse.Namespace(**vars(args))
    for k, v in dict(
        base_url="http://host.docker.internal:8000/v1",
        model=C.EXPECTED_MODEL,
        api_key=None,
        temperature=1.0,
        top_p=0.95,
        presence_penalty=0.0,
        top_k=20,
        min_p=0.0,
        repetition_penalty=1.0,
        reasoning_effort="high",
        no_preserve_thinking=False,
        extra_body=None,
        max_tokens=0,
        step_limit=STEP_LIMIT,
        repo=str(REPO_DEFAULT),
        harbor=str(HARBOR_DEFAULT),
        concurrency=5,
        repeats=1,
        agent_timeout_mult=1.0,
    ).items():
        setattr(ns, k, v)
    cfg = mswea_config(ns)
    assert (
        cfg["model"]["model_kwargs"]["extra_body"]["top_k"] == 20 and "max_tokens" not in cfg["model"]["model_kwargs"]
    )
    assert cfg["model"]["model_kwargs"]["extra_body"]["chat_template_kwargs"]["reasoning_effort"] == "high"
    cmd = harbor_cmd(ns, spec["lists"]["tb41-4h"], td, "job", cfg_path=td / "c.yaml", overlay=td / "o.yaml")
    assert cmd.count("-i") == N_4H
    print(f"\nselftest OK ({td}); config:\n{json.dumps(cfg, indent=1)}\ncommand: {shlex.join(cmd)}")


# ---------------------------------------------------------------- cli
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prep")
    p.add_argument("--repo", default=str(REPO_DEFAULT))
    p.set_defaults(func=prep)

    def common(p):
        p.add_argument("--eval", choices=["tb41-4h", "tb41-cpu63", "tb41-66"], default="tb41-4h")
        p.add_argument("--tasks", default=None, help="comma-separated task names (overrides --eval)")
        p.add_argument("--repo", default=str(REPO_DEFAULT))
        p.add_argument("--harbor", default=str(HARBOR_DEFAULT))
        p.add_argument("--out", required=True, help="jobs dir; the job is <out>/<job-name>")
        p.add_argument("--job-name", default="job")
        p.add_argument("--concurrency", type=int, default=5)

    r = sub.add_parser("run")
    common(r)
    r.add_argument(
        "--base-url",
        required=True,
        help="as the task container sees it, e.g. http://host.docker.internal:8000/v1 (server must listen on 0.0.0.0)",
    )
    r.add_argument("--check-url", default=None, help="as the host sees it (default: base-url with 127.0.0.1)")
    r.add_argument("--model", default=C.EXPECTED_MODEL)
    r.add_argument("--api-key", default=None)
    r.add_argument("--repeats", type=int, default=1, help="trials per task (AA: 3)")
    r.add_argument("--step-limit", type=int, default=STEP_LIMIT)
    r.add_argument("--agent-timeout-mult", type=float, default=1.0, help="x the tasks' 8 h agent timeout")
    r.add_argument(
        "--max-tokens",
        type=int,
        default=0,
        help="0 = omit (a fixed 262144 would be rejected once prompt + max_tokens > max_model_len)",
    )
    r.add_argument("--temperature", type=float, default=C.CARD_SAMPLING["temperature"])
    r.add_argument("--top-p", type=float, default=C.CARD_SAMPLING["top_p"])
    r.add_argument("--presence-penalty", type=float, default=C.CARD_SAMPLING["presence_penalty"])
    r.add_argument("--top-k", type=int, default=C.CARD_EXTRA_BODY["top_k"])
    r.add_argument("--min-p", type=float, default=C.CARD_EXTRA_BODY["min_p"])
    r.add_argument("--repetition-penalty", type=float, default=C.CARD_EXTRA_BODY["repetition_penalty"])
    r.add_argument("--reasoning-effort", default="high", choices=["xhigh", "high", "low", "off"])
    r.add_argument("--no-preserve-thinking", action="store_true")
    r.add_argument("--extra-body", default=None)
    r.add_argument("--print-only", action="store_true", help="write config, print the harbor command, run nothing")
    r.set_defaults(func=run)

    o = sub.add_parser("oracle")
    common(o)
    o.set_defaults(func=oracle)

    s = sub.add_parser("score")
    s.add_argument("job")
    s.set_defaults(func=score)

    t = sub.add_parser("selftest")
    t.add_argument("--scratch", default=None)
    t.set_defaults(func=selftest)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
