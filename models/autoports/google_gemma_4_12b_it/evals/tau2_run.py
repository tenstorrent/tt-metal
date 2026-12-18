#!/usr/bin/env python3
"""tau2-bench (v1.0.1) against an OpenAI endpoint: agent and user simulator both served by the local endpoint.

  tau2_run.py --endpoint http://127.0.0.1:8000/v1 --out DIR [--domains airline retail telecom]
              [--num-trials 1] [--concurrency 16] [--num-tasks N] [--task-ids ...]

Run with any python; it calls the tau2 venv (EVALS_WORK/venvs/tau2). One subprocess per domain, results in
DIR/<domain>/results.json, score summary in DIR/summary.json (pass^1 per domain, Wilson 95%, average over
the domains as the card's 'Tau2 (average over 3)').

Deviations from a card-style run are recorded in DIR/tau2_flags.json: user simulator and the NL-assertion
judge are the local model (no external API), the user simulator runs with thinking off at temperature 0
(tau2's default), and thinking is kept in the agent's history within a turn (the card's rule), which tau2
itself drops.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

VENV = common.WORK / "venvs" / "tau2"
SRC = common.WORK / "src" / "tau2-bench"
TAU2_TAG = "v1.0.1"


# ----------------------------------------------------------------------------- child: run one domain in-process
def child(a) -> int:
    import json as _json

    from tau2.utils import llm_utils

    if a.keep_reasoning:
        orig = llm_utils.to_litellm_messages

        def with_reasoning(messages):
            out = orig(messages)
            # attach the thinking of assistant messages after the last user message (tool-call turns), as the
            # Gemma 4 card asks; the chat template re-renders it as a thought channel.
            last_user = max((i for i, m in enumerate(out) if m["role"] == "user"), default=-1)
            ai = 0
            for src, dst in zip(
                [m for m in messages if m.role == "assistant"], [m for m in out if m["role"] == "assistant"]
            ):
                raw = getattr(src, "raw_data", None) or {}
                try:
                    msg = raw["choices"][0]["message"]
                except Exception:  # noqa: BLE001
                    continue
                r = msg.get("reasoning_content") or msg.get("reasoning")
                if r and out.index(dst) > last_user:
                    dst["reasoning_content"] = r
                ai += 1
            return out

        llm_utils.to_litellm_messages = with_reasoning

    # NL-assertion judge: local model, thinking off, temperature 0; strip ``` fences from its JSON.
    import tau2.evaluator.evaluator_nl_assertions as nla

    judge_args = _json.loads(a.judge_llm_args)
    nla.DEFAULT_LLM_NL_ASSERTIONS = a.judge_llm
    nla.DEFAULT_LLM_NL_ASSERTIONS_ARGS = judge_args
    gen = nla.generate

    def gen_stripped(*args, **kw):
        m = gen(*args, **kw)
        c = (m.content or "").strip()
        if c.startswith("```"):
            c = c.split("\n", 1)[1] if "\n" in c else c
            c = c.rsplit("```", 1)[0]
        m.content = c.strip()
        return m

    nla.generate = gen_stripped

    from tau2.cli import main

    sys.argv = ["tau2", "run"] + a.passthrough
    return main() or 0


# ----------------------------------------------------------------------------- parent
def llm_args(a, role: str) -> dict:
    base = {"api_base": common.endpoint_base(a.endpoint), "api_key": common.api_key(), "timeout": a.request_timeout}
    if role == "agent":
        return {
            **base,
            "temperature": a.temperature,
            "top_p": a.top_p,
            "max_tokens": a.max_tokens,
            "extra_body": {
                "top_k": a.top_k,
                "chat_template_kwargs": common.THINKING_ON if a.thinking else common.THINKING_OFF,
            },
        }
    return {  # user simulator and judge
        **base,
        "temperature": 0.0,
        "max_tokens": a.user_max_tokens,
        "extra_body": {"chat_template_kwargs": common.THINKING_ON if a.user_thinking else common.THINKING_OFF},
    }


def summarize(out: Path, domains: list[str]) -> dict:
    res = {}
    for d in domains:
        p = out / d / "sim" / "results.json"
        if not p.exists():
            res[d] = {"error": "no results.json"}
            continue
        j = json.loads(p.read_text())
        sims = j.get("simulations", [])
        k = n = 0
        term, errs = {}, 0
        tok = 0
        per_task: dict = {}
        for s in sims:
            r = (s.get("reward_info") or {}).get("reward")
            n += 1
            ok = r is not None and r >= 0.999
            k += int(ok)
            term[str(s.get("termination_reason"))] = term.get(str(s.get("termination_reason")), 0) + 1
            per_task.setdefault(s.get("task_id"), []).append(int(ok))
            for m in s.get("messages", []):
                u = (m.get("usage") or {}) if m.get("role") == "assistant" else {}
                tok += (u.get("completion_tokens") or 0) if isinstance(u, dict) else 0
        lo, hi = common.wilson(k, n)
        res[d] = {
            "k": k,
            "n": n,
            "pass1": k / n if n else None,
            "ci95": [lo, hi],
            "text": common.fmt_ci(k, n),
            "terminations": term,
            "agent_and_user_completion_tokens": tok,
            "tasks": len(per_task),
        }
    ok = [v for v in res.values() if v.get("pass1") is not None]
    avg = sum(v["pass1"] for v in ok) / len(ok) if ok else None
    return {
        "domains": res,
        "average_pass1": avg,
        "average_text": None
        if avg is None
        else f"{100 * avg:.1f}% over {len(ok)} domains (card: 69.0 = (75.0+77.6+54.4)/3)",
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--endpoint", required=True)
    ap.add_argument("--model", default=common.SERVED_MODEL_NAME)
    ap.add_argument("--out", required=True)
    ap.add_argument("--domains", nargs="+", default=["airline", "retail", "telecom"])
    ap.add_argument("--num-trials", type=int, default=1)
    ap.add_argument("--concurrency", type=int, default=16, help="simulations in flight per domain")
    ap.add_argument("--split-concurrency", action="store_true", help="divide --concurrency across the domains")
    ap.add_argument("--num-tasks", type=int)
    ap.add_argument("--task-ids", nargs="+")
    ap.add_argument("--max-steps", type=int, default=200, help="tau2 default")
    ap.add_argument("--max-errors", type=int, default=10, help="tau2 default")
    ap.add_argument("--seed", type=int, default=300, help="tau2 default")
    ap.add_argument("--temperature", type=float, default=common.CARD_SAMPLING["temperature"])
    ap.add_argument("--top-p", type=float, default=common.CARD_SAMPLING["top_p"])
    ap.add_argument("--top-k", type=int, default=common.CARD_SAMPLING["top_k"])
    ap.add_argument("--max-tokens", type=int, default=32768, help="output cap per agent call (the card states none)")
    ap.add_argument("--user-max-tokens", type=int, default=2048)
    ap.add_argument("--thinking", type=int, default=1)
    ap.add_argument("--user-thinking", type=int, default=0)
    ap.add_argument("--keep-reasoning", type=int, default=1)
    ap.add_argument("--request-timeout", type=int, default=3600)
    ap.add_argument("--timeout", type=int, default=0, help="tau2 per-simulation timeout, 0 = tau2 default")
    # child-mode plumbing
    ap.add_argument("--_child", action="store_true")
    ap.add_argument("--judge-llm")
    ap.add_argument("--judge-llm-args")
    ap.add_argument("passthrough", nargs="*")
    a = ap.parse_args(argv)
    if a._child:
        return child(a)

    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    py = str(VENV / "bin" / "python")
    head = subprocess.run(["git", "-C", str(SRC), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    agent_args, user_args = llm_args(a, "agent"), llm_args(a, "user")
    flags = {
        "when": common.now_utc(),
        "args": vars(a),
        "tau2_bench": {"tag": TAU2_TAG, "commit": head, "task_split": "base (airline 50, retail 114, telecom 114)"},
        "agent_llm": f"openai/{a.model}",
        "agent_llm_args": {k: v for k, v in agent_args.items() if k != "api_key"},
        "user_llm": f"openai/{a.model}",
        "user_llm_args": {k: v for k, v in user_args.items() if k != "api_key"},
        "judge_llm": f"openai/{a.model}",
        "deviations": [
            "user simulator is the local model (card: unknown, tau2 default gpt-4.1), thinking off, temperature 0",
            "NL-assertion judge (retail) is the local model (tau2 default gpt-4.1)",
            "agent keeps its thinking in history within a turn (tau2 drops it); card rule",
            "tau2 version, trials per task and max steps of the card unknown (v1.0.1 defaults used)",
        ],
    }
    (out / "tau2_flags.json").write_text(json.dumps(flags, indent=1))
    # Every domain gets the full concurrency: the server queues what exceeds its batch, so the device stays full
    # until the last domain ends.  (A static split left telecom at 5 in flight for hours once airline and retail
    # finished: tau2 long2, 19:52Z.)  --split-concurrency restores the old split.
    per = max(1, a.concurrency // len(a.domains)) if a.split_concurrency else a.concurrency
    env = dict(os.environ, TAU2_DATA_DIR=str(SRC / "data"), OPENAI_API_KEY=common.api_key(), LITELLM_LOG="ERROR")
    procs = []
    for d in a.domains:
        pt = [
            "--domain",
            d,
            "--agent-llm",
            f"openai/{a.model}",
            "--agent-llm-args",
            json.dumps(agent_args),
            "--user-llm",
            f"openai/{a.model}",
            "--user-llm-args",
            json.dumps(user_args),
            "--num-trials",
            str(a.num_trials),
            "--max-concurrency",
            str(per),
            "--max-steps",
            str(a.max_steps),
            "--max-errors",
            str(a.max_errors),
            "--seed",
            str(a.seed),
            "--save-to",
            str(out / d / "sim"),
            "--task-split-name",
            "base",
            "--log-level",
            "ERROR",
            "--auto-resume",
        ]
        if a.num_tasks:
            pt += ["--num-tasks", str(a.num_tasks)]
        if a.task_ids:
            pt += ["--task-ids", *a.task_ids]
        if a.timeout:
            pt += ["--timeout", str(a.timeout)]
        cmd = [
            py,
            str(Path(__file__)),
            "--endpoint",
            a.endpoint,
            "--model",
            a.model,
            "--out",
            str(out),
            "--_child",
            "--judge-llm",
            f"openai/{a.model}",
            "--judge-llm-args",
            json.dumps(user_args),
            "--keep-reasoning",
            str(a.keep_reasoning),
            "--",
        ] + pt
        (out / d).mkdir(exist_ok=True)
        lf = open(out / d / "run.log", "a")
        print(f"[{d}] " + " ".join(cmd[:6]) + " ...", flush=True)
        procs.append((d, subprocess.Popen(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)))
    rc = 0
    for d, p in procs:
        r = p.wait()
        print(f"[{d}] exit {r}", flush=True)
        rc = rc or r
    summ = summarize(out, a.domains)
    (out / "summary.json").write_text(json.dumps(summ, indent=1))
    for d, v in summ["domains"].items():
        print(f"  {d:8s} {v.get('text') or v}  terminations={v.get('terminations')}")
    print("  average:", summ["average_text"])
    return rc


if __name__ == "__main__":
    sys.exit(main())
