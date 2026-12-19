# SPDX-License-Identifier: Apache-2.0

import argparse
import collections
import json
import math
import re
import statistics
from pathlib import Path


def read_json(path):
    return json.loads(path.read_text())


def iter_rows(path):
    """Read one complete logged reply at a time, including its ID lists."""
    if path.is_file():
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                yield json.loads(line)


def read_rows(path):
    return list(iter_rows(path))


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def score(correct, total):
    if total == 0:
        return {"correct": correct, "total": total, "percent": None, "wilson_95_percent": None}
    z = 1.959963984540054
    p = correct / total
    denominator = 1 + z**2 / total
    midpoint = (p + z**2 / (2 * total)) / denominator
    half = z * math.sqrt((p * (1 - p) + z**2 / (4 * total)) / total) / denominator
    return {
        "correct": correct,
        "total": total,
        "percent": 100 * p,
        "wilson_95_percent": [100 * max(0.0, midpoint - half), 100 * min(1.0, midpoint + half)],
    }


def summarize(tasks, passed):
    by_difficulty = collections.defaultdict(list)
    for task in tasks:
        by_difficulty[task["difficulty"]].append(task["id"])
    return {
        "overall": score(sum(task["id"] in passed for task in tasks), len(tasks)),
        "by_difficulty": {
            level: score(len(passed.intersection(ids)), len(ids)) for level, ids in by_difficulty.items()
        },
    }


def audit_candidates(path, task_id):
    if not path.is_file():
        return None
    project = re.escape(task_id.partition("__")[2].rsplit("-", 1)[0])
    # Search model-written command text, where these patterns are leads for human review.
    patterns = [r"\bgit\s+(?:fetch|pull|clone|cherry-pick|show|log\s+--all)\b", r"\b(?:curl|wget|gh)\b"]
    # A task image can include a newer source tree even without a
    # download. Surface reads of installed code as well as remote patches.
    patterns.extend(
        [
            r"\b(?:site|dist)-packages\b",
            r"\binspect\.(?:getsource|getsourcelines|getfile)\b",
            r"\b(?:raw\.githubusercontent\.com|api\.github\.com|codeload\.github\.com)\b",
            r"\bgithub\.com/[^/\s]+/[^/\s]+/(?:pull|commit|blob|raw|compare)/",
            r"\b(?:pip[0-9.]*|uv|conda|poetry)\b[^\n;]*\b(?:download|install)\b",
        ]
    )
    if project:
        patterns.append(rf"\b(?:pip|uv|conda|poetry)\b[^\n;]*\binstall\b[^\n;]*\b{project}\b")
    pattern = re.compile("|".join(patterns), re.I)
    hits = []
    for step in read_json(path).get("steps", []):
        if step.get("source") != "agent":
            continue
        snippets = [step.get("message", "")]
        snippets.extend(json.dumps(call.get("arguments", "")) for call in step.get("tool_calls", []))
        for text in snippets:
            if isinstance(text, str) and (match := pattern.search(text)):
                hits.append(
                    {"step": step.get("step_id"), "excerpt": text[max(0, match.start() - 40) : match.end() + 180]}
                )
    return hits


def harbor_trials(root, tasks, suite):
    results = {}
    expected = {task["id"] for task in tasks}
    for artifact in sorted((root / "harbor").glob("*/*/result.json")):
        result = read_json(artifact)
        task_id = result["task_name"].rsplit("/", 1)[-1]
        if task_id not in expected or task_id in results:
            raise ValueError(f"Unexpected or duplicate Harbor task {task_id} at {artifact}")
        verifier = result.get("verifier_result") or {}
        reward = (verifier.get("rewards") or {}).get("reward")
        if reward not in (0, 1, None):
            raise ValueError(f"Expected binary Harbor reward for {task_id}. Got {reward!r}.")
        exception = result.get("exception_info") or {}
        raw_pass = reward == 1 and result.get("reward_valid", not exception)
        trajectory = artifact.parent / "agent" / "trajectory.json"
        results[task_id] = {
            "trial_name": result["trial_name"],
            "reward": reward,
            "passed": raw_pass,
            "exception": exception.get("exception_type"),
            "unscored": reward is None or not result.get("reward_valid", not exception),
            "runtime_s": duration(result.get("started_at"), result.get("finished_at")),
            "agent_version": (result.get("agent_info") or {}).get("version"),
            "task_checksum": result.get("task_checksum"),
            "trajectory": str(trajectory.relative_to(root)) if trajectory.is_file() else None,
        }
        if suite == "swe" and raw_pass:
            results[task_id]["fetch_audit_candidates"] = audit_candidates(trajectory, task_id)
    return results


def duration(start, finish):
    if start and finish:
        from datetime import datetime

        return (datetime.fromisoformat(finish) - datetime.fromisoformat(start)).total_seconds()
    return None


def scan_reply(row):
    flags = []
    if row.get("finish_reason") == "length":
        flags.append("output_cap")
    if row.get("status") != 200 or row.get("error") or (row.get("stream") and not row.get("stream_done")):
        flags.append("incomplete_transport")
    if not row.get("usage"):
        flags.append("missing_usage")
    combined = row["content"] + "\n" + row["reasoning"]
    if "\ufffd" in combined or re.search(r"<\|(?:content_|end_message|message_)[^\n]*?\|>", combined):
        flags.append("replacement_or_control_token")
    words = re.findall(r"\w+", combined.lower())
    # Look for contiguous repetition, including replies that hit their cap.
    for width in (6, 12, 24, 48, 96):
        if any(
            words[end - 4 * width : end] == words[end - width : end] * 4
            for end in range(4 * width, len(words) + 1, width)
        ):
            flags.append("repeated_text")
            break
    if (
        len(combined) >= 100
        and len(re.findall(r"[\u3040-\u30ff\u3400-\u9fff\u0400-\u04ff]", combined)) > len(combined) / 4
    ):
        flags.append("review_script_change")
    return flags


def metric_values(text):
    metrics = {}
    for line in text.splitlines():
        match = re.match(r"^(vllm:[a-zA-Z0-9_]+)(?:\{([^}]*)\})?\s+([\d.eE+-]+)", line)
        if match:
            name, labels, value = match.groups()
            source = re.search(r'source="([^"]+)"', labels or "")
            if source:
                name += "/" + source.group(1)
            metrics[name] = metrics.get(name, 0.0) + float(value)
    return metrics


def worker_counts(root):
    paths = [root / f"sampling-{edge}.json" for edge in ("before", "after")]
    if not all(p.is_file() for p in paths):
        return None
    before, after = map(read_json, paths)
    delta = {k: after[k] - before[k] for k in ("host", "full", "filtered", "prefill_tokens")}
    if min(delta.values()) < 0:
        raise ValueError("Counter reset within one evaluation")
    total = delta["host"] + delta["full"] + delta["filtered"]
    return dict(delta, decode_steps=total, host_step_fraction=delta["host"] / total if total else None)


def server_accounting(root, rows, elapsed_s):
    start_path = root / "metrics-before.txt"
    end_path = root / "metrics-after.txt"
    start = metric_values(start_path.read_text()) if start_path.is_file() else {}
    end = metric_values(end_path.read_text()) if end_path.is_file() else {}
    deltas = {name: value - start[name] for name, value in end.items() if name in start and value >= start[name]}
    usage_rows = [row for row in rows if row.get("usage")]
    total_out = sum(row["usage"]["completion_tokens"] for row in usage_rows)
    total_prompt = sum(row["usage"]["prompt_tokens"] for row in usage_rows)
    cached_counts = [(row["usage"].get("prompt_tokens_details") or {}).get("cached_tokens") for row in usage_rows]
    cached_available = bool(cached_counts) and all(count is not None for count in cached_counts)
    cached = sum(cached_counts) if cached_available else None
    request_prefill = deltas.get("vllm:request_prefill_time_seconds_sum")
    request_decode = deltas.get("vllm:request_decode_time_seconds_sum")
    options = [
        (row["usage"]["completion_tokens"] - 1, row["elapsed_s"] - row["first_token_s"])
        for row in usage_rows
        if row["first_token_s"] is not None and row["usage"]["completion_tokens"] > 1
    ]
    timed_tokens = sum(tokens for tokens, _ in options)
    timed_s = sum(seconds for _, seconds in options)
    time_to_first = [row["first_token_s"] for row in rows if row["first_token_s"] is not None]
    # Non-streaming Harbor agents get one HTTP response at the end. Use
    # dedicated-engine histograms over exactly the eval interval, excluding
    # both startup and preflight. TTFT includes queueing. For decode, each
    # request contributes one fewer interval than generated tokens.
    n_ttft = deltas.get("vllm:time_to_first_token_seconds_count")
    s_ttft = deltas.get("vllm:time_to_first_token_seconds_sum")
    n_itl = deltas.get("vllm:inter_token_latency_seconds_count")
    s_itl = deltas.get("vllm:inter_token_latency_seconds_sum")
    complete = (
        bool(rows)
        and len(rows) == len(usage_rows) == n_ttft
        and n_itl == total_out - len(rows)
        and all(row["usage"]["completion_tokens"] >= 1 for row in usage_rows)
    )
    # A client may leave before final usage, e.g. a task timeout.
    # Keep the engine's own counts separate in that case. Never infer
    # billable usage, client receipts or trial success from these counters.
    generated = deltas.get("vllm:generation_tokens_total")
    consistent = (
        bool(rows)
        and n_ttft == len(rows)
        and n_itl is not None
        and n_itl + n_ttft == generated
        and generated >= total_out
        and all(v is not None and math.isfinite(v) and v >= 0 for v in (s_ttft, s_itl))
    )
    return {
        "engine_counters": {
            "generated_tokens": generated,
            "prompt_tokens": deltas.get("vllm:prompt_tokens_total"),
            "ttft_sum_s": s_ttft,
            "interval_sum_s": s_itl,
            "consistent": consistent,
            "tokens_without_proxy_usage": generated - total_out if consistent else None,
            "output_tokens_per_wall_s": generated / elapsed_s if consistent and elapsed_s else None,
        },
        "requests": len(rows),
        "sampling": worker_counts(root),
        "requests_with_usage": len(usage_rows),
        "usage_coverage": len(usage_rows) / len(rows) if rows else None,
        "completion_tokens": total_out,
        "prompt_tokens": total_prompt,
        "cached_prompt_tokens": cached,
        "cached_prompt_fraction": cached / total_prompt if cached is not None and total_prompt else None,
        "end_to_end_total_output_tokens_per_s": total_out / elapsed_s if elapsed_s else None,
        "streaming_output_tokens_per_s_per_user": timed_tokens / timed_s if timed_s else None,
        "streaming_mean_ttft_s": statistics.fmean(time_to_first) if time_to_first else None,
        "engine_intervals": n_itl,
        "engine_ttft_count": n_ttft,
        "engine_timing_matches_usage": complete,
        "engine_mean_ttft_s": s_ttft / n_ttft if complete and s_ttft is not None else None,
        "engine_output_tokens_per_s_per_user": n_itl / s_itl if complete and n_itl and s_itl else None,
        "preemptions": deltas.get("vllm:num_preemptions_total"),
        "prompt_tokens_by_source": {
            name.split("/", 1)[1]: value
            for name, value in deltas.items()
            if name.startswith("vllm:prompt_tokens_by_source_total/")
        },
        "request_prefill_time_share": (
            request_prefill / (request_prefill + request_decode)
            if request_prefill is not None and request_decode is not None and request_prefill + request_decode
            else None
        ),
        "device_prefill_time_share": None,
        "device_host_gap_s_per_step": None,
        "recomputed_prompt_tokens": None,
    }


def generate(root, audit=None):
    plan = read_json(root / "plan.json")
    suite = plan["family"]
    tasks = plan["tasks"]
    if suite == "gpqa":
        results = {row["task_id"]: row for row in read_rows(root / "answers.jsonl")}
    else:
        results = harbor_trials(root, tasks, suite)
    raw_passed = {task_id for task_id, row in results.items() if row["passed"]}
    rows = []
    sessions = {
        result.get("trial_name") + "__agent": task_id for task_id, result in results.items() if result.get("trial_name")
    }
    flags = []
    for row in iter_rows(root / "replies.jsonl"):
        # The full log is retained for trajectory replay. Accounting only
        # needs these fields once we finish scanning a reply.
        rows.append({key: row[key] for key in ("usage", "elapsed_s", "first_token_s") if key in row})
        if findings := scan_reply(row):
            flags.append(
                {
                    "task_id": row.get("task_id") or sessions.get(row.get("session_id")),
                    "session_id": row.get("session_id"),
                    "response_id": row.get("response_id"),
                    "findings": findings,
                }
            )
    report = {
        "reference_percent": plan["recipe"]["reference_percent"],
        "reference_source": plan["recipe"]["reference_source"],
        "reference_setup": plan["recipe"]["reference_setup"],
        "raw": summarize(tasks, raw_passed),
        "missing_results": [task["id"] for task in tasks if task["id"] not in results],
        "unscored_results": [task_id for task_id, result in results.items() if result.get("unscored")],
        "elapsed_hours": plan.get("elapsed_hours"),
        "estimated_model_hours": plan["estimate"]["model_hours"],
        "service": server_accounting(root, rows, (plan.get("elapsed_hours") or 0) * 3600),
        "reply_scan": flags,
        "results": results,
    }
    if suite == "swe":
        decisions = read_json(audit) if audit else {}
        for task_id, decision in decisions.items():
            if (
                task_id not in raw_passed
                or decision.get("verdict") not in {"clean", "fetched_fix"}
                or not decision.get("evidence", "").strip()
            ):
                raise ValueError(
                    f"Expected a clean or fetched_fix verdict with evidence for a raw solve. Got {task_id}."
                )
        pending = sorted(raw_passed - decisions.keys())
        report["fetch_audit_pending"] = pending
        report["fetch_audit_decisions"] = decisions
        report["audited"] = (
            None
            if pending
            else summarize(
                tasks, {task_id for task_id, decision in decisions.items() if decision["verdict"] == "clean"}
            )
        )
    write_json(root / "summary.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description="Summarize one eval attempt and attach optional SWE audit decisions.")
    parser.add_argument("attempt", type=Path)
    parser.add_argument("--audit", type=Path)
    args = parser.parse_args()
    generate(args.attempt, args.audit)


if __name__ == "__main__":
    main()
