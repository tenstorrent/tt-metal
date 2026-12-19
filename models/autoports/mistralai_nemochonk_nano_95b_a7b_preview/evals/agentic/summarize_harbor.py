#!/usr/bin/env python3
"""Score a Harbor job dir: pass@1 (reward == 1 means every test passed) averaged over samples, per task and overall,
95% Wilson interval over trials, infrastructure failures counted separately (and as failures in the headline score, as AA
does), tokens, steps, exit statuses, agent and verifier wall times.

  summarize_harbor.py <jobs/<job>> --out summary.json --ref 32.8
"""
import argparse, json, math
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

# exceptions that are infrastructure, not the model's attempt (anything Harbor raises before or around the agent)
INFRA = {"EnvironmentStartTimeoutError", "AgentSetupTimeoutError", "ImageRegistryUnavailableError", "HealthcheckError",
         "NetworkConnectionError", "RewardFileNotFoundError", "RewardFileEmptyError", "DownloadVerifierDirError",
         "AddTestsDirError", "ComposeLoadError", "MemoryLimitExceededError", "CancelledError", "RuntimeError"}


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (100 * max(0, c - h), 100 * min(1, c + h))


def secs(span):
    try:
        a, b = (datetime.fromisoformat(span[k].replace("Z", "+00:00")) for k in ("started_at", "finished_at"))
        return (b - a).total_seconds()
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("job"); ap.add_argument("--out"); ap.add_argument("--ref", type=float)
    a = ap.parse_args()
    job = Path(a.job)
    trials = []
    for f in sorted(job.glob("*/result.json")):
        r = json.loads(f.read_text())
        vr = r.get("verifier_result") or {}
        reward = (vr.get("rewards") or {}).get("reward", vr.get("reward"))
        exc = (r.get("exception_info") or {}).get("exception_type")
        ar = r.get("agent_result") or {}
        tdir = f.parent
        exit_status, steps = None, None
        tj = tdir / "agent" / "mini-swe-agent.trajectory.json"
        if tj.exists():
            try:
                t = json.loads(tj.read_text())
                exit_status = (t.get("info") or {}).get("exit_status")
                steps = (((t.get("info") or {}).get("model_stats") or {}).get("api_calls"))
            except Exception:
                pass
        # an agent loop that ended on a model/API exception (e.g. InternalServerError) is a serving failure, not an attempt
        api_err = exit_status not in (None, "Submitted", "LimitsExceeded", "TimeExceeded", "FormatError")
        trials.append(dict(task=r["task_name"].split("/")[-1], trial=r["trial_name"], reward=reward, exception=exc,
                           infra=exc in INFRA or api_err, exit_status=exit_status, steps=steps,
                           n_in=ar.get("n_input_tokens"), n_cache=ar.get("n_cache_tokens"), n_out=ar.get("n_output_tokens"),
                           agent_s=secs(r.get("agent_execution") or {}), verifier_s=secs(r.get("verifier") or {}),
                           total_s=secs(r)))
    n = len(trials)
    passed = sum(1 for t in trials if t["reward"] is not None and float(t["reward"]) >= 1.0)
    infra = [t for t in trials if t["infra"]]
    per_task = defaultdict(list)
    for t in trials:
        per_task[t["task"]].append(1.0 if (t["reward"] is not None and float(t["reward"]) >= 1.0) else 0.0)
    task_mean = {k: sum(v) / len(v) for k, v in per_task.items()}
    score = 100 * sum(task_mean.values()) / len(task_mean) if task_mean else 0.0
    n_ok = n - len(infra)
    passed_ok = sum(1 for t in trials if not t["infra"] and t["reward"] is not None and float(t["reward"]) >= 1.0)
    tot = lambda k: sum(t[k] or 0 for t in trials)
    s = dict(job=str(job), n_trials=n, n_tasks=len(per_task), passed=passed, score_pass1=round(score, 1),
             wilson95=[round(x, 1) for x in wilson(passed, n)], reference=a.ref,
             n_infra=len(infra), infra=[(t["trial"], t["exception"]) for t in infra],
             score_excl_infra=round(100 * passed_ok / n_ok, 1) if n_ok else None,
             exceptions=dict(Counter(t["exception"] for t in trials if t["exception"])),
             exit_statuses=dict(Counter(t["exit_status"] for t in trials)),
             tokens=dict(input=tot("n_in"), cached=tot("n_cache"), output=tot("n_out")),
             mean_output_tokens=round(tot("n_out") / n) if n else 0,
             mean_agent_min=round(sum(t["agent_s"] or 0 for t in trials) / max(1, n) / 60, 1),
             mean_steps=round(sum(t["steps"] or 0 for t in trials) / max(1, n), 1),
             per_task={k: v for k, v in sorted(task_mean.items())}, trials=trials)
    print(f"{job.name}: pass@1 {s['score_pass1']} ({passed}/{n} trials, {len(per_task)} tasks; 95% Wilson "
          f"{s['wilson95'][0]}-{s['wilson95'][1]}) ref {a.ref}; infra failures {len(infra)}; excl. infra {s['score_excl_infra']}")
    print(f"  exit statuses {s['exit_statuses']}; exceptions {s['exceptions']}")
    print(f"  tokens out {s['tokens']['output']} (mean {s['mean_output_tokens']}/trial), in {s['tokens']['input']} "
          f"(cached {s['tokens']['cached']}); mean agent {s['mean_agent_min']} min, {s['mean_steps']} steps")
    for t in trials:
        print(f"  {t['trial']:<45} reward={t['reward']} exc={t['exception']} exit={t['exit_status']} steps={t['steps']} "
              f"out={t['n_out']} agent={round((t['agent_s'] or 0) / 60, 1)}min verify={round((t['verifier_s'] or 0) / 60, 1)}min")
    if a.out:
        Path(a.out).write_text(json.dumps(s, indent=1))


if __name__ == "__main__":
    main()
