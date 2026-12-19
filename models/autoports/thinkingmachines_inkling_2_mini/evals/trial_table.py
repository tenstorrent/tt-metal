# SPDX-License-Identifier: Apache-2.0
"""Join scored Harbor tasks, logged calls and human audit decisions without emitting model text."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

from report import iter_rows, read_json, summarize


def reconcile(plan, summary, replies):
    tasks = plan["tasks"]
    ids = {t["id"] for t in tasks}
    results = summary["results"]
    if len(ids) != len(tasks) or set(results) - ids or set(summary["missing_results"]) != ids - results.keys():
        raise ValueError("Trial set disagrees with the plan")
    raw = {k for k, r in results.items() if r["passed"]}
    if summarize(tasks, raw) != summary["raw"]:
        raise ValueError("Reported score disagrees with trial outcomes")

    decisions = summary.get("fetch_audit_decisions", {})
    if plan["family"] == "swe":
        if set(decisions) != raw or summary["fetch_audit_pending"]:
            raise ValueError("All solves require an audit")
        for key, d in decisions.items():
            if d["verdict"] not in {"clean", "fetched_fix"} or not d["evidence"].strip():
                raise ValueError(f"Missing audit evidence for {key}")
        clean = {k for k, d in decisions.items() if d["verdict"] == "clean"}
        if summarize(tasks, clean) != summary["audited"]:
            raise ValueError("Reported audited score disagrees with decisions")
    elif plan["family"] != "terminal" or decisions:
        raise ValueError("Expected a SWE or Terminal evaluation")

    sessions = {r["trial_name"] + "__agent": k for k, r in results.items()}
    if len(sessions) != len(results):
        raise ValueError("Ambiguous trial name")

    def identify(row):
        trial = sessions.get(row.get("session_id"))
        task = row.get("task_id") or trial
        if task not in ids or (trial is not None and trial != task):
            raise ValueError("Unmatched or inconsistent call identity")
        return task

    usage = defaultdict(Counter)
    for row in replies:
        data = usage[identify(row)]
        data["requests"] += 1
        if u := row.get("usage"):
            data["requests_with_usage"] += 1
            data["completion_tokens"] += u["completion_tokens"]
            data["prompt_tokens"] += u["prompt_tokens"]
            cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens")
            if cached is not None:
                data["cached_prompt_tokens"] += cached
            else:
                data["missing_cache"] += 1
    totals = sum(usage.values(), Counter())
    for k in ("requests", "requests_with_usage", "completion_tokens", "prompt_tokens", "cached_prompt_tokens"):
        reported = summary["service"][k]
        if k == "cached_prompt_tokens" and (totals["missing_cache"] or not totals["requests_with_usage"]):
            if reported is not None:
                raise ValueError("Missing cache observations")
        elif totals[k] != reported:
            raise ValueError(f"Unreconciled total for {k}")
    flags = defaultdict(Counter)
    for row in summary["reply_scan"]:
        flags[identify(row)].update(row["findings"])

    for task in tasks:
        key = task["id"]
        result = results.get(key)
        if result is None:
            status = "missing"
        elif result["passed"]:
            # Harbor can grade a valid on-disk solution after the agent times out.
            status = f"pass ({result['exception']})" if result.get("exception") else "pass"
        elif result["exception"]:
            status = result["exception"]
        else:
            status = "unscored" if result["unscored"] else "fail"
        yield key, task["difficulty"], status, (result or {}).get("runtime_s"), usage[key], flags[key], decisions.get(
            key
        )


def render(rows):
    yield "Calls show usage records / logged requests. Only calls with usage contribute token counts."
    yield "Fresh inputs exclude cached tokens. A dash indicates no measurement or no applicable audit."
    yield ""
    yield "| Task | Difficulty | Verifier | Audit | Seconds | Calls | Fresh inputs | Output | Reply flags |"
    yield "|---|---|---|---|---:|---:|---:|---:|---|"
    evidence = []
    for key, difficulty, status, seconds, usage, flags, decision in rows:
        findings = ", ".join(f"{k} ×{n}" for k, n in sorted(flags.items())) or "—"
        complete = usage["requests_with_usage"]
        counts = f"{complete}/{usage['requests']}"
        fresh = usage["prompt_tokens"] - usage["cached_prompt_tokens"]
        inputs = f"{fresh:,}" if complete and not usage["missing_cache"] else "—"
        output = f"{usage['completion_tokens']:,}" if complete else "—"
        time = f"{seconds:.1f}" if seconds is not None else "—"
        audit = decision["verdict"] if decision else "—"
        yield f"| `{key}` | {difficulty} | {status} | {audit} | {time} | {counts} | {inputs} | {output} | {findings} |"
        if decision:
            evidence.append(f"- `{key}` ({audit}) " + " ".join(decision["evidence"].split()))
    if evidence:
        yield ""
        yield "### Evidence for each SWE solve"
        yield ""
        yield from evidence


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("attempt", type=Path)
    root = parser.parse_args().attempt
    plan = read_json(root / "plan.json")
    summary = read_json(root / "summary.json")
    print("\n".join(render(reconcile(plan, summary, iter_rows(root / "replies.jsonl")))))
