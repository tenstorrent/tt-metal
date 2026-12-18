#!/usr/bin/env python3
"""DeepSWE (datacurve/deep-swe, 113 tasks) runner: mini-SWE-agent against an OpenAI-compatible server, one Docker
sandbox per task (network none, as the tasks' allow_internet=false), the dataset's own verifier for scoring.

  run     the agent loop + verifier for each task            (needs a server)
  oracle  apply the reference patch / nothing, then verify     (needs no server: proves images + verifier work)
  prepull docker pull the task images

The agent runs on the host and talks to the model server there; its shell commands run in the container with
`docker exec`, so the container needs no network at all.
"""
import argparse
import concurrent.futures as cf
import json
import os
import subprocess
import sys
import tempfile
import time
import traceback
import uuid
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("MSWEA_SILENT_STARTUP", "1")
os.environ.setdefault("MSWEA_COST_TRACKING", "ignore_errors")
os.environ.setdefault("MSWEA_CONFIGURED", "true")
import common as C

C.setup_env()

NAME_PREFIX = "qwen4p300-"
LABEL = "qwen4p300-evals=1"
INFRA_VERIFIER_CODES = {2, 3, 4, 5, 6, 7}  # verifier script's own error exits (not test failures)


# ---------------------------------------------------------------- dataset
def load_tasks():
    import pandas as pd
    from huggingface_hub import hf_hub_download

    spec = json.load(open(C.EVALS_DIR / "tasks.json"))["deepswe"]
    p = hf_hub_download(
        "datacurve/deep-swe", "data/test-00000-of-00001.parquet", repo_type="dataset", revision=spec["revision"]
    )
    df = pd.read_parquet(p)
    return spec, {r["task_id"]: r.to_dict() for _, r in df.iterrows()}


def select(spec, tasks, args):
    if getattr(args, "tasks", None):
        ids = args.tasks.split(",")
    else:
        ids = [x["id"] for x in spec["short"]] if args.eval == "deepswe-short" else list(spec["deepswe113"])
    for i in ids:
        if i not in tasks:
            sys.exit(f"unknown task {i}")
    return ids


# ---------------------------------------------------------------- docker
def sh(cmd, timeout=None, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, **kw)


def have_image(img):
    return sh(["docker", "image", "inspect", img]).returncode == 0


def pull(img, retries=3):
    for i in range(retries):
        r = sh(["docker", "pull", "-q", img], timeout=3600)
        if r.returncode == 0:
            return True
        time.sleep(10 * (i + 1))
    return False


def start_container(task, name_hint, lifetime):
    name = f"{NAME_PREFIX}{name_hint}-{uuid.uuid4().hex[:6]}"[:120]
    cmd = [
        "docker",
        "run",
        "-d",
        "--name",
        name,
        "--label",
        LABEL,
        "--network",
        "none",
        "--cpus",
        str(int(task["cpus"])),
        "--memory",
        f"{int(task['memory_mb'])}m",
        "-w",
        "/app",
        task["docker_image"],
        "sleep",
        str(int(lifetime)),
    ]
    r = sh(cmd, timeout=900)
    if r.returncode != 0:
        raise RuntimeError(f"docker run failed: {r.stderr.strip()[:500]}")
    return name


def rm_container(name):
    sh(["docker", "rm", "-f", name], timeout=120)


def verify(task, name, out_dir):
    """Run the dataset's verifier in the (agent-modified) container; returns dict(reward, exit_code, ...)."""
    t0 = time.time()
    td = Path(tempfile.mkdtemp(prefix="qwen4p300-ver-"))
    (td / "test.patch").write_text(task["test_patch"])
    (td / "test.sh").write_text(task["verifier_script"])
    for c in (
        ["docker", "exec", name, "mkdir", "-p", "/tests", "/logs/verifier", "/logs/artifacts"],
        ["docker", "cp", str(td / "test.patch"), f"{name}:/tests/test.patch"],
        ["docker", "cp", str(td / "test.sh"), f"{name}:/tests/test.sh"],
    ):
        r = sh(c, timeout=300)
        if r.returncode != 0:
            return dict(reward=None, exit_code=None, infra=f"verifier setup failed: {r.stderr[:300]}")
    tmo = int(task["verifier_timeout_sec"])
    try:
        r = sh(["docker", "exec", "-w", "/app", name, "bash", "/tests/test.sh"], timeout=tmo)
        rc, log, timed_out = r.returncode, (r.stdout or "") + (r.stderr or ""), False
    except subprocess.TimeoutExpired as e:
        rc, timed_out = None, True
        log = (
            (e.stdout or b"").decode(errors="replace") if isinstance(e.stdout, bytes) else (e.stdout or "")
        ) + f"\n[runner] verifier timed out after {tmo}s\n"
    (out_dir / "verifier.log").write_text(log)
    rw = sh(["docker", "exec", name, "cat", "/logs/verifier/reward.txt"], timeout=60)
    reward = None
    if rw.returncode == 0 and rw.stdout.strip() in ("0", "1"):
        reward = int(rw.stdout.strip())
    sh(["docker", "cp", f"{name}:/logs/artifacts/model.patch", str(out_dir / "model.patch")], timeout=60)
    res = dict(reward=reward, exit_code=rc, timed_out=timed_out, verifier_seconds=round(time.time() - t0, 1))
    if reward is None and not timed_out:
        res["infra"] = f"verifier exit {rc} with no reward.txt"
    return res


# ---------------------------------------------------------------- agent
def agent_configs(mode):
    import yaml
    from minisweagent.config import builtin_config_dir

    base = yaml.safe_load(
        open(
            builtin_config_dir / "benchmarks" / "swebench.yaml"
            if mode == "tools"
            else builtin_config_dir / "mini_textbased.yaml"
        )
    )
    return base


INSTANCE_TOOLS = """<task_description>
{{task}}
</task_description>

<instructions>
You are a software engineer working in a git checkout of the repository at /app (the working directory of every command).
Implement the change the task description asks for in the source files of the repository. Your working tree is graded
afterwards by hidden tests that exercise the described behaviour; you may add or edit tests of your own, and you should run the project's
existing tests to check that you do not break anything. The environment is already set up with the project's dependencies; the sandbox has
no network access.

For each response, write a short THOUGHT about what you are doing, then call the bash tool (one or more calls).
Directory and environment variable changes do not persist between commands: every command runs in a new subshell, so prefix a command with
`cd /app &&` or set variables inline when needed. Use non-interactive flags; do not start editors.

When you are finished, do NOT commit; just leave your changes in the working tree and submit with this exact command on its own:

echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT

After that command you cannot continue working.
</instructions>"""

INSTANCE_TEXT = """Please solve this task in the git repository at /app (the working directory of every command): {{task}}

Your working tree is graded afterwards by hidden tests that exercise the described behaviour. You can run bash commands and edit files; you may add tests of
your own and should run the project's existing tests. The environment already has the project's dependencies; the sandbox has no network access.

## Important Rules
1. Every response must contain exactly one action, enclosed in a ```mswea_bash_command block, preceded by a THOUGHT.
2. Directory and environment variable changes are not persistent; every action runs in a new subshell. Prefix commands with `cd /app &&` when needed.
3. Do not commit. When finished, leave the changes in the working tree and submit with this command on its own:

```mswea_bash_command
echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT
```
After that you cannot continue working."""


def make_model(args, task_id, replylog):
    from minisweagent.exceptions import LimitsExceeded
    from minisweagent.models.litellm_model import LitellmModel
    from minisweagent.models.litellm_textbased_model import LitellmTextbasedModel
    from minisweagent.models.utils.actions_toolcall import BASH_TOOL
    from openai.types.chat import ChatCompletion

    Base = LitellmModel if args.mode == "tools" else LitellmTextbasedModel

    class Model(Base):
        abort_exceptions = Base.abort_exceptions + [C.ChatError]
        task = task_id
        n_calls = 0

        def _calculate_cost(self, response):
            return {"cost": 0.0}

        def _prepare_messages_for_api(self, messages):
            out = []
            for m in messages:
                m = {k: v for k, v in m.items() if k != "extra" and v is not None}
                if m.get("role") == "assistant":
                    for k in ("reasoning", "reasoning_content"):
                        if k in m and (args.no_preserve_thinking or not m[k]):
                            del m[k]
                    if "tool_calls" in m and not m["tool_calls"]:
                        del m["tool_calls"]
                    m.pop("function_call", None)
                    if m.get("content") is None:
                        m["content"] = ""
                out.append(m)
            return out

        def _query(self, messages, **kw):
            Model.n_calls += 0
            body = C.build_body(
                args.model,
                messages,
                args.max_tokens,
                args.temperature,
                args.top_p,
                args.presence_penalty,
                args.top_k,
                args.min_p,
                args.repetition_penalty,
                dict(
                    C.CARD_CHAT_TEMPLATE_KWARGS,
                    reasoning_effort=args.reasoning_effort,
                    preserve_thinking=not args.no_preserve_thinking,
                ),
                extra_body=json.loads(args.extra_body) if args.extra_body else None,
                tools=[BASH_TOOL] if args.mode == "tools" else None,
            )
            self.call_idx = getattr(self, "call_idx", 0) + 1
            t0 = time.time()
            try:
                resp, info = C.post_chat(args.base_url, body, args.api_key, timeout=args.request_timeout)
            except C.ChatError as e:
                replylog.write(
                    dict(task=task_id, call=self.call_idx, error=str(e)[:2000], fatal=e.fatal, n_messages=len(messages))
                )
                raise
            ch = resp["choices"][0]
            replylog.write(
                dict(
                    task=task_id,
                    call=self.call_idx,
                    ts=datetime.now(timezone.utc).isoformat(),
                    response_id=resp.get("id"),
                    n_messages=len(messages),
                    seconds=round(time.time() - t0, 1),
                    max_tokens_sent=body.get("max_tokens"),
                    finish_reason=ch.get("finish_reason"),
                    usage=resp.get("usage"),
                    response=resp,
                )
            )
            try:
                return ChatCompletion.model_validate(resp)
            except Exception:
                return ChatCompletion.model_construct(**resp)

        def query(self, messages, **kw):
            try:
                return super().query(messages, **kw)
            except C.ChatError as e:
                status = (
                    "ContextExceeded"
                    if e.fatal and "context" in str(e).lower()
                    else ("ModelRequestRejected" if e.fatal else "InfraModelError")
                )
                raise LimitsExceeded(
                    {
                        "role": "exit",
                        "content": status,
                        "extra": {"exit_status": status, "submission": "", "error": str(e)[:1000]},
                    }
                )

    cfgm = agent_configs(args.mode)["model"]
    m = Model(
        model_name=args.model,
        observation_template=cfgm["observation_template"],
        **({"format_error_template": cfgm["format_error_template"]} if "format_error_template" in cfgm else {}),
    )
    return m


def make_env(container, args):
    from minisweagent.environments.docker import DockerEnvironment

    class Env(DockerEnvironment):
        def _start_container(self):  # container is started by us (named, labelled, network none)
            self.container_id = container

        def cleanup(self):
            pass

    cfg = agent_configs(args.mode)["environment"]
    return Env(
        image="unused",
        cwd="/app",
        timeout=args.command_timeout,
        interpreter=["bash", "-c"],
        env={"PAGER": "cat", "MANPAGER": "cat", "LESS": "-R", "PIP_PROGRESS_BAR": "off", "TQDM_DISABLE": "1"},
    )


def run_task(args, task, replylog, out_root):
    tid = task["task_id"]
    out = out_root / tid
    out.mkdir(parents=True, exist_ok=True)
    res = dict(
        task_id=tid,
        language=task["language"],
        started=datetime.now(timezone.utc).isoformat(),
        status="infra",
        exit_status=None,
    )
    t0 = time.time()
    name = None
    try:
        if not have_image(task["docker_image"]) and not pull(task["docker_image"]):
            raise RuntimeError("image pull failed")
        agent_to = int(args.agent_timeout or task["agent_timeout_sec"])
        name = start_container(task, tid, agent_to + int(task["verifier_timeout_sec"]) + 1800)
        res["container"] = name
        if args.oracle:
            res["exit_status"] = f"oracle-{args.oracle}"
            if args.oracle == "reference":
                tmp = out / "reference.patch"
                tmp.write_text(task["reference_patch"])
                for c in (
                    ["docker", "cp", str(tmp), f"{name}:/tmp/reference.patch"],
                    [
                        "docker",
                        "exec",
                        "-w",
                        "/app",
                        name,
                        "git",
                        "apply",
                        "--whitespace=nowarn",
                        "/tmp/reference.patch",
                    ],
                ):
                    r = sh(c, timeout=300)
                    if r.returncode != 0:
                        raise RuntimeError(f"reference patch: {r.stderr[:500]}")
        else:
            from minisweagent.agents.default import DefaultAgent

            cfg = agent_configs(args.mode)
            model = make_model(args, tid, replylog)
            env = make_env(name, args)
            tmpl = INSTANCE_TOOLS if args.mode == "tools" else INSTANCE_TEXT
            agent = DefaultAgent(
                model,
                env,
                system_template=cfg["agent"]["system_template"],
                instance_template=tmpl,
                step_limit=args.step_limit,
                cost_limit=0,
                wall_time_limit_seconds=agent_to,
                max_consecutive_format_errors=args.max_format_errors,
                output_path=out / "traj.json",
            )
            info = agent.run(task["problem_statement"])
            res["exit_status"] = info.get("exit_status")
            res["n_calls"] = agent.n_calls
        res["agent_seconds"] = round(time.time() - t0, 1)
        if res["exit_status"] in ("InfraModelError",):
            res["status"] = "infra"
            res["note"] = "model server unreachable/5xx: rerun with --retry-infra"
        else:
            v = verify(task, name, out)
            res.update(v)
            if v.get("infra"):
                res["status"] = "infra"
            else:
                res["status"] = "pass" if v["reward"] == 1 else "fail"
    except Exception as e:
        res["error"] = f"{type(e).__name__}: {e}"
        res["traceback"] = traceback.format_exc()[-3000:]
        res["status"] = "infra"
    finally:
        if name and not args.keep_containers:
            rm_container(name)
    res["wall_seconds"] = round(time.time() - t0, 1)
    (out / "result.json").write_text(json.dumps(res, indent=1))
    return res


# ---------------------------------------------------------------- commands
def summarize(results, ids, args, started):
    import collections

    L = []
    n = len(ids)
    k = sum(results[i]["status"] == "pass" for i in ids if i in results)
    infra = [i for i in ids if i in results and results[i]["status"] == "infra"]
    L.append(f"DeepSWE {args.eval} | model {getattr(args, 'model', '-')} | mode {getattr(args, 'mode', '-')}")
    L.append(f"resolved (infra failures counted as fail): {C.fmt_score(k, n)}  [finished {len(results)}/{n}]")
    if infra:
        L.append(f"infra failures {len(infra)}: {infra}  (resolved excluding them: {C.fmt_score(k, n - len(infra))})")
    d = collections.defaultdict(lambda: [0, 0])
    for i in ids:
        if i in results:
            d[results[i]["language"]][0] += results[i]["status"] == "pass"
            d[results[i]["language"]][1] += 1
    L.append("by language: " + "; ".join(f"{a}: {x}/{y}" for a, (x, y) in sorted(d.items())))
    L.append("exit statuses: " + str(dict(collections.Counter(r.get("exit_status") for r in results.values()))))
    w = sorted(r["wall_seconds"] for r in results.values())
    if w:
        L.append(
            f"task wall seconds: median {w[len(w)//2]}, max {w[-1]}; model calls per task: "
            + str(sorted(r.get("n_calls", 0) for r in results.values()))
        )
    L.append(f"wall (this invocation): {time.time()-started:.0f}s")
    return "\n".join(L)


def cmd_run(args):
    spec, tasks = load_tasks()
    ids = select(spec, tasks, args)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if not args.oracle:
        C.check_server(args.base_url, args.model, args.api_key)
    cfg = {k: v for k, v in vars(args).items() if k not in ("api_key", "func")}
    cfg["started_utc"] = datetime.now(timezone.utc).isoformat()
    cfg["task_ids"] = ids
    (out / f"config.{int(time.time())}.json").write_text(json.dumps(cfg, indent=1))
    replylog = C.JsonlLog(out / "replies.jsonl")
    results = {}
    for i in ids:
        f = out / i / "result.json"
        if f.exists():
            r = json.load(open(f))
            if r["status"] == "infra" and args.retry_infra:
                continue
            results[i] = r
    todo = [i for i in ids if i not in results]
    print(f"{len(ids)} tasks; {len(results)} done, {len(todo)} to run, concurrency {args.concurrency}", flush=True)
    started = time.time()
    with cf.ThreadPoolExecutor(args.concurrency) as ex:
        futs = {ex.submit(run_task, args, tasks[i], replylog, out): i for i in todo}
        for f in cf.as_completed(futs):
            r = f.result()
            results[r["task_id"]] = r
            print(
                f"{r['task_id']}: {r['status']} exit={r.get('exit_status')} calls={r.get('n_calls')} wall={r['wall_seconds']}s "
                f"{r.get('error','')[:200]}",
                flush=True,
            )
            (out / "results.jsonl").write_text("\n".join(json.dumps(x) for x in results.values()) + "\n")
    summ = summarize(results, ids, args, started)
    (out / "summary.txt").write_text(summ + "\n")
    print("\n" + summ)


def cmd_prepull(args):
    spec, tasks = load_tasks()
    ids = select(spec, tasks, args)
    todo = [i for i in ids if not have_image(tasks[i]["docker_image"])]
    print(f"{len(ids)} tasks, {len(todo)} images to pull", flush=True)
    with cf.ThreadPoolExecutor(args.parallel) as ex:
        for i, ok in zip(todo, ex.map(lambda i: pull(tasks[i]["docker_image"]), todo)):
            print(i, "ok" if ok else "FAILED", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--eval", choices=["deepswe-short", "deepswe113"], default="deepswe-short")
        p.add_argument("--tasks", default=None, help="comma-separated task ids (overrides --eval list)")

    r = sp.add_parser("run")
    common(r)
    r.add_argument("--base-url")
    r.add_argument("--model", default=C.EXPECTED_MODEL)
    r.add_argument("--api-key", default=None)
    r.add_argument("--out", required=True)
    r.add_argument(
        "--mode",
        choices=["tools", "text"],
        default="tools",
        help="tools: OpenAI tool calls (server needs --enable-auto-tool-choice + the model's tool parser); text: ```bash blocks",
    )
    r.add_argument("--concurrency", type=int, default=4)
    r.add_argument(
        "--step-limit", type=int, default=1000, help="model calls per task; the wall-time limit is the cap that bites"
    )
    r.add_argument(
        "--agent-timeout", type=int, default=0, help="seconds per task; 0 = the task's own agent timeout (5400)"
    )
    r.add_argument("--command-timeout", type=int, default=600, help="seconds per shell command")
    r.add_argument("--request-timeout", type=int, default=3600)
    r.add_argument("--max-format-errors", type=int, default=5, help="consecutive unparsable replies before giving up")
    r.add_argument("--max-tokens", type=int, default=C.DEFAULT_MAX_TOKENS)
    r.add_argument("--temperature", type=float, default=C.CARD_SAMPLING["temperature"])
    r.add_argument("--top-p", type=float, default=C.CARD_SAMPLING["top_p"])
    r.add_argument("--presence-penalty", type=float, default=C.CARD_SAMPLING["presence_penalty"])
    r.add_argument("--top-k", type=int, default=C.CARD_EXTRA_BODY["top_k"])
    r.add_argument("--min-p", type=float, default=C.CARD_EXTRA_BODY["min_p"])
    r.add_argument("--repetition-penalty", type=float, default=C.CARD_EXTRA_BODY["repetition_penalty"])
    r.add_argument("--reasoning-effort", default="high", choices=["xhigh", "high", "low", "off"])
    r.add_argument("--no-preserve-thinking", action="store_true")
    r.add_argument("--extra-body", default=None)
    r.add_argument("--retry-infra", action="store_true", help="rerun tasks that ended as infra failures")
    r.add_argument("--keep-containers", action="store_true")
    r.set_defaults(func=cmd_run, oracle=None)

    o = sp.add_parser("oracle", help="no model: apply the reference patch (or nothing) and run the verifier")
    common(o)
    o.add_argument("--out", required=True)
    o.add_argument("--which", choices=["reference", "none"], default="reference")
    o.add_argument("--concurrency", type=int, default=2)
    o.add_argument("--keep-containers", action="store_true")
    o.add_argument("--retry-infra", action="store_true")
    o.set_defaults(
        func=lambda a: (
            setattr(a, "oracle", a.which),
            setattr(a, "agent_timeout", 0),
            setattr(a, "model", "-"),
            setattr(a, "mode", "-"),
            cmd_run(a),
        )
    )

    pp = sp.add_parser("prepull")
    common(pp)
    pp.add_argument("--parallel", type=int, default=3)
    pp.set_defaults(func=cmd_prepull)
    a = ap.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
