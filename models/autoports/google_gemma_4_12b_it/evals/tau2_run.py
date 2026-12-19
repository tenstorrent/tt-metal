#!/usr/bin/env python
"""tau2-bench (airline, retail, telecom; base split = 50/114/114 tasks) against an OpenAI-compatible endpoint.
Agent = the served model; user simulator = the SAME served model (no external API key here; deviation from the card's unknown simulator).
python tau2_run.py --base-url URL --model NAME [--domains airline,retail,telecom] [--num-tasks N] [--trials 1] [--concurrency 12]"""
import argparse
import json
import os
import statistics
import subprocess
import time

from common import *

T2 = f"{DATA}/tau2-bench"
VENV = f"{DATA}/tau2venv/bin"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--domains", default="airline,retail,telecom")
    ap.add_argument("--num-tasks", type=int, default=None)
    ap.add_argument("--trials", type=int, default=1)
    ap.add_argument("--concurrency", type=int, default=12)
    ap.add_argument("--max-steps", type=int, default=200)
    ap.add_argument("--max-tokens", type=int, default=16384)
    ap.add_argument("--agent-thinking", default="on", choices=["on", "off"])
    ap.add_argument("--user-thinking", default="off", choices=["on", "off"])
    # agent thinking of the current step's tool-call turns sent back in the history (card: keep thinking across
    # tool calls); off = tau2's own history (content and tool calls only), the setup of runs before 2026-12-19 09:40Z
    ap.add_argument("--preserve-thinking", default="on", choices=["on", "off"])
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    tag = a.out or f"{DATA}/results/tau2_{time.strftime('%Y%m%dT%H%M%S')}"
    os.makedirs(os.path.dirname(tag), exist_ok=True)

    def llm_args(th):
        return json.dumps(
            dict(
                api_base=a.base_url,
                api_key="x",
                temperature=1.0,
                top_p=0.95,
                max_tokens=a.max_tokens,
                extra_body=dict(top_k=64, chat_template_kwargs=dict(enable_thinking=th == "on")),
            )
        )

    t0 = time.time()
    per = {}
    rewards_all = []
    steps = []
    for d in a.domains.split(","):
        name = f"{os.path.basename(tag)}_{d}"
        cmd = [
            f"{VENV}/python",
            os.path.join(os.path.dirname(os.path.abspath(__file__)), "tau2_judged.py"),
            "run",
            "--domain",
            d,
            "--agent-llm",
            f"openai/{a.model}",
            "--user-llm",
            f"openai/{a.model}",
            "--agent-llm-args",
            llm_args(a.agent_thinking),
            "--user-llm-args",
            llm_args(a.user_thinking),
            "--num-trials",
            str(a.trials),
            "--max-steps",
            str(a.max_steps),
            "--max-concurrency",
            str(a.concurrency),
            "--save-to",
            name,
            "--auto-resume",
            # communicate-info facts by the original substring match (tau2's scorer before its semantic LLM judge,
            # and the scorer of results recorded without one); keeps an LLM judge out of airline/telecom scoring
            "--communicate-scorer",
            "substring",
        ]
        if a.num_tasks:
            cmd += ["--num-tasks", str(a.num_tasks)]
        env = dict(os.environ, OPENAI_API_KEY="x", OPENAI_API_BASE=a.base_url)
        env.update(TAU2_JUDGE_MODEL=f"openai/{a.model}", TAU2_JUDGE_BASE=a.base_url)
        env["TAU2_PRESERVE_THINKING"] = "1" if a.preserve_thinking == "on" else "0"
        site = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tau2_site")
        env["PYTHONPATH"] = site + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        td = time.time()
        subprocess.call(cmd, cwd=T2, env=env)
        rp = f"{T2}/data/simulations/{name}/results.json"
        sims = json.load(open(rp))["simulations"] if os.path.exists(rp) else []
        rs = [(s["reward_info"] or {}).get("reward", 0.0) or 0.0 for s in sims]
        usage = [s.get("agent_usage") for s in sims if s.get("agent_usage")]
        per[d] = dict(
            n_sims=len(sims),
            reward_mean=100 * sum(rs) / max(1, len(rs)),
            pass1=100 * sum(r >= 0.999 for r in rs) / max(1, len(rs)),
            wall_seconds=time.time() - td,
            infra_errors=sum(1 for s in sims if s.get("termination_reason") == "infrastructure_error"),
            termination={
                k: sum(1 for s in sims if s.get("termination_reason") == k)
                for k in {s.get("termination_reason") for s in sims}
            },
            mean_duration=statistics.mean([s["duration"] for s in sims]) if sims else None,
            results=rp,
        )
        rewards_all.append(per[d]["reward_mean"])
    score = sum(rewards_all) / len(rewards_all)  # card: average over the 3 domains
    n_sims = sum(p["n_sims"] for p in per.values())
    res = dict(
        eval="tau2",
        score=score,
        card_reference=69.0,
        card_per_domain=dict(airline=75.0, retail=77.6, telecom=54.4),
        score_definition="mean over domains of mean reward (pass^1 averaged over trials)",
        per_domain=per,
        n_simulations=n_sims,
        wall_seconds=time.time() - t0,
        tokens="see per-domain results.json (agent_usage) and server metrics",
        ci95_note="binomial approx: +-1.96*sqrt(p(1-p)/n) per domain over tasks*trials; trials of one task are correlated",
        setup=dict(
            tau2_commit=subprocess.run(
                ["git", "-C", T2, "rev-parse", "HEAD"], capture_output=True, text=True
            ).stdout.strip(),
            split="base",
            user_simulator="same served model, thinking=" + a.user_thinking,
            judges="NL-assertion and env-interface LLMs = same served model, t=0, thinking off (tau2 defaults gpt-5.4-mini / gpt-4.1 need an external key); communicate-info by substring match (original tau2 scorer), not the semantic gpt-5.5 judge",
            agent_thinking=a.agent_thinking,
            preserve_thinking=a.preserve_thinking + " (tool-call turns after the last user message, as 'reasoning')",
            sampling=dict(temperature=1.0, top_p=0.95, top_k=64),
            max_tokens=a.max_tokens,
            max_steps=a.max_steps,
            trials=a.trials,
            concurrency=a.concurrency,
            base_url=a.base_url,
            model=a.model,
        ),
    )
    ci = {
        d: 1.96 * (max(p["pass1"] / 100 * (1 - p["pass1"] / 100), 1e-9) / max(1, p["n_sims"])) ** 0.5 * 100
        for d, p in per.items()
    }
    res["ci95_pass1_per_domain_pts"] = ci
    write_result(tag + ".json", res)
    print(json.dumps({k: res[k] for k in ("score", "wall_seconds", "n_simulations")}))


if __name__ == "__main__":
    main()
