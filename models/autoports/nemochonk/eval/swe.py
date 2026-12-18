"""Prepare, run and score fixed SWE-bench Verified subsets."""

import argparse
import hashlib
import importlib.metadata
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

from common import (
    HERE,
    SAMPLING,
    TASKS,
    anomaly_flags,
    collect_metrics,
    counter_delta,
    dump,
    score,
    snapshot,
    token_counts,
)
from swe_images import QUALIFIED, STOCK, check_local, check_run, verify_evidence

MINI_VERSION = "2.4.6"
VERIFIER_VERSION = "4.1.0"
STEPS = 250
GENERATION_CAP = 16384
API_TIMEOUT = 1800
API_ATTEMPTS = 2
VERIFY_TIMEOUT = 1800
FETCH = re.compile(
    r"\bgit\s+(?:\S+\s+)*(?:fetch|pull|clone)\b|https?://(?:[^/\s]+\.)?github(?:usercontent)?\.com\b", re.I
)


def task_ids(task_set):
    short = TASKS["swe"]["short"]
    long = TASKS["swe"]["swe100"]
    selected = {"swe-easy": short[:1], "swe-hard": short[1:], "swe-short": short, "swe10": long[:10], "swe100": long}
    return selected[task_set]


def prepare(args):
    from pyarrow.parquet import read_table
    from swebench.harness.test_spec.test_spec import make_test_spec

    expected_versions = {"swebench": VERIFIER_VERSION, "mini-swe-agent": MINI_VERSION}
    for pkg, version in expected_versions.items():
        if importlib.metadata.version(pkg) != version:
            raise ValueError(f"Expected {pkg}=={version}")
    rows = read_table(args.parquet).to_pylist()
    by_id = {row["instance_id"]: row for row in rows}
    if len(rows) != 500 or len(by_id) != 500:
        raise ValueError("Expected 500 unique SWE-bench Verified rows")

    chosen = []
    for entry in task_ids(args.task_set):
        row = by_id[entry["id"]]
        if row["difficulty"].strip() != entry["difficulty"]:
            raise ValueError(f"Unexpected difficulty for {entry['id']}: {row['difficulty']!r}")
        chosen.append(row)
    parquet_sha = hashlib.sha256(args.parquet.read_bytes()).hexdigest()
    evidence = None
    image_tag = STOCK
    if args.image_manifest is not None:
        evidence = verify_evidence(
            json.loads(args.image_manifest.read_text()), chosen, TASKS["swe"]["revision"], parquet_sha, make_test_spec
        )
        check_local(evidence)
        image_tag = QUALIFIED
    output = args.out.resolve()
    server_config = args.server_config.read_text() if args.server_config else None
    output.mkdir(parents=True, exist_ok=False)
    agent_data = output / "agent_dataset"
    agent_data.mkdir()
    agent_rows = [
        {
            "instance_id": row["instance_id"],
            "problem_statement": row["problem_statement"],
            "image_name": make_test_spec(row, instance_image_tag=image_tag, env_image_tag=image_tag).instance_image_key,
        }
        for row in chosen
    ]
    truth = output / "verifier_dataset.json"
    runs = output / "agent"
    dump(truth, chosen)
    dump(agent_data / "test.json", agent_rows)
    model = f"openai/{args.model}"
    sample = {key: SAMPLING[key] for key in ("temperature", "top_p")}
    sample["extra_body"] = {key: SAMPLING[key] for key in ("min_p", "reasoning_effort")}
    config = {
        "model": {
            "model_class": "swe_model.LoggedModel",
            "model_name": model,
            "cost_tracking": "ignore_errors",
            "model_kwargs": {
                **sample,
                "max_tokens": GENERATION_CAP,
                "drop_params": False,
                "timeout": API_TIMEOUT,
                "api_base": args.api_base,
                "parallel_tool_calls": True,
            },
        },
        "agent": {"step_limit": STEPS, "cost_limit": 0},
        "environment": {"run_args": ["--rm", "--network", "bridge"], "container_timeout": "2h"},
    }
    config_path = output / "agent.yaml"
    dump(config_path, config)  # JSON is a YAML subset.
    py = sys.executable
    image_cmd = [
        py,
        "-m",
        "swebench.harness.prepare_images",
        "--dataset_name",
        str(truth),
        "--tag",
        image_tag,
        "--env_image_tag",
        image_tag,
        "--max_workers",
        str(args.workers),
    ]
    agent_cmd = [
        py,
        "-m",
        "minisweagent.run.benchmarks.swebench",
        "--subset",
        str(agent_data),
        "--split",
        "test",
        "--output",
        str(runs),
        "--workers",
        str(args.workers),
        "-c",
        "swebench.yaml",
        "-c",
        str(config_path),
    ]
    verify_cmd = [
        py,
        "-m",
        "swebench.harness.run_evaluation",
        "--dataset_name",
        str(truth),
        "--predictions_path",
        str(runs / "preds.json"),
        "--run_id",
        args.task_set,
        "--namespace",
        "none",
        "--instance_image_tag",
        image_tag,
        "--env_image_tag",
        image_tag,
        "--cache_level",
        "instance",
        "--timeout",
        str(VERIFY_TIMEOUT),
        "--max_workers",
        str(args.workers),
        "--report_dir",
        str(output),
    ]
    manifest = {
        "dataset_revision": TASKS["swe"]["revision"],
        "parquet_sha256": parquet_sha,
        "task_set": args.task_set,
        "tasks": task_ids(args.task_set),
        "card_reference": None,
        "versions": expected_versions,
        "workers": args.workers,
        "image_tag": image_tag,
        "model": model,
        "server_config": server_config,
        "image_command": image_cmd,
        "agent_command": agent_cmd,
        "verify_command": verify_cmd,
        "tasks_metadata": {row["instance_id"]: row["repo"] for row in chosen},
        "agent_config": config,
        "model_attempts": API_ATTEMPTS,
    }
    if evidence is not None:
        manifest["image_evidence"] = evidence
    dump(output / "manifest.json", manifest)
    return manifest


def review_candidates(trajectory, repo):
    package = re.escape(repo.split("/")[-1])
    install = re.compile(rf"\b(?:pip\d*|uv pip|conda)\s+install\b[^\n;&]*\b{package}\b", re.I)
    candidates = []
    response_ids = set()
    flags = []
    for msg in trajectory.get("messages", []):
        if msg.get("role") != "assistant":
            continue
        extra = msg.get("extra", {})
        response = extra.get("response") or {}
        if response.get("id"):
            response_ids.add(response["id"])
        for choice in response.get("choices", []):
            if choice.get("finish_reason") == "length":
                flags.append("output_cap")
        for field in ("content", "reasoning_content", "reasoning"):
            text = msg.get(field)
            if isinstance(text, str):
                flags.extend(anomaly_flags(text))
        for tool_call in msg.get("tool_calls") or []:
            try:
                command = json.loads(tool_call.get("function", {}).get("arguments", "{}")).get("command", "")
            except (ValueError, AttributeError):
                continue
            if FETCH.search(command) or install.search(command):
                candidates.append(command)
    return candidates, sorted(response_ids), sorted(set(flags))


def summarize(output, report_path, audits_path):
    manifest = json.loads((output / "manifest.json").read_text())
    report = json.loads(report_path.read_text())
    solved = set(report["resolved_ids"])
    expected = {entry["id"] for entry in manifest["tasks"]}
    if not solved <= expected:
        raise ValueError("Verifier report includes tasks absent from the manifest")
    audits = json.loads(audits_path.read_text()) if audits_path else {}
    for task, audit in audits.items():
        if task not in solved or audit["verdict"] not in ("clean", "used_fetched_fix") or not audit["evidence"].strip():
            raise ValueError(f"Invalid audit entry for {task}")
    rows = []
    for entry in manifest["tasks"]:
        task = entry["id"]
        path = output / "agent" / task / f"{task}.traj.json"
        trajectory = json.loads(path.read_text()) if path.exists() else {}
        candidates, response_ids, flags = review_candidates(trajectory, manifest["tasks_metadata"][task])
        audit = audits.get(task)
        rows.append(
            {
                "id": task,
                "level": entry["difficulty"],
                "correct": task in solved,
                "audit": audit,
                "audited_correct": task in solved and audit is not None and audit["verdict"] == "clean",
                "review_candidates": candidates,
                "response_ids": response_ids,
                "flags": flags,
                "exit_status": trajectory.get("info", {}).get("exit_status"),
            }
        )
    pending = [row["id"] for row in rows if row["correct"] and not row["audit"]]
    result = {
        "card_reference": None,
        "raw": score(rows),
        "audited": score(rows, "audited_correct") if not pending else None,
        "awaiting_audit": pending,
        "rows": rows,
        "serving": json.loads((output / "serving.json").read_text()) if (output / "serving.json").exists() else None,
        "verifier_counts": {k: v for k, v in report.items() if k.endswith("_instances")},
    }
    dump(output / "summary.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("task_set", choices=("swe-easy", "swe-hard", "swe-short", "swe10", "swe100"))
    prep.add_argument(
        "--parquet",
        type=Path,
        default=snapshot("swe", "princeton-nlp/SWE-bench_Verified", "data/test-00000-of-00001.parquet"),
    )
    prep.add_argument("--image-manifest", type=Path, help="Use the qualified local image set instead of stock tags")
    prep.add_argument("--out", type=Path, required=True)
    prep.add_argument("--api-base", default="http://127.0.0.1:8000/v1")
    prep.add_argument("--model", default="mistralai/NemoChonk-Nano-95B-A7B-Preview")
    prep.add_argument("--server-config", type=Path)
    prep.add_argument("--workers", type=int, default=4)
    execute = sub.add_parser("execute")
    execute.add_argument("phase", choices=("image", "agent", "verify"))
    execute.add_argument("--out", type=Path, required=True)
    summarize_args = sub.add_parser("score")
    summarize_args.add_argument("--out", type=Path, required=True)
    summarize_args.add_argument("--report", type=Path, required=True)
    summarize_args.add_argument("--audits", type=Path)
    args = parser.parse_args()
    output = args.out.resolve()
    if args.mode == "prepare":
        if args.workers <= 0:
            parser.error("Workers must be positive")
        prepare(args)
    elif args.mode == "execute":
        manifest = json.loads((output / "manifest.json").read_text())
        check_run(output, manifest)
        run_env = os.environ.copy()
        run_env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(HERE), run_env.get("PYTHONPATH"))))
        run_env["NEMOCHONK_SWE_REPLY_LOG"] = str(output / "model_replies.jsonl")
        run_env.setdefault("OPENAI_API_KEY", "EMPTY")
        api_base = manifest["agent_config"]["model"]["model_kwargs"]["api_base"]
        if args.phase == "agent":
            run_env["MSWEA_MODEL_RETRY_STOP_AFTER_ATTEMPT"] = str(manifest.get("model_attempts", API_ATTEMPTS))
            before = collect_metrics(api_base, output / "metrics.before.txt")
        start = time.monotonic()
        status = subprocess.run(manifest[f"{args.phase}_command"], cwd=output, env=run_env, check=False)
        elapsed = time.monotonic() - start
        dump(output / f"{args.phase}_timing.json", {"wall_s": elapsed, "returncode": status.returncode})
        if args.phase == "agent":
            after = collect_metrics(api_base, output / "metrics.after.txt")
            reply_log = output / "model_replies.jsonl"
            usages = []
            capped = 0
            if reply_log.exists():
                with reply_log.open(encoding="utf-8") as replies:
                    for line in replies:
                        response = json.loads(line)["response"]
                        if response.get("usage"):
                            usages.append(response["usage"])
                        capped += any(choice.get("finish_reason") == "length" for choice in response.get("choices", []))
            tokens = token_counts(usages)
            serving = {
                **tokens,
                "wall_s": elapsed,
                "capped_replies": capped,
                "aggregate_output_tokens_per_s": tokens["output_tokens"] / elapsed,
                "preemptions": counter_delta(before, after, "vllm:num_preemptions_total"),
            }
            for key, metric in (
                ("mean_ttft_s", "vllm:time_to_first_token_seconds"),
                ("mean_inter_token_latency_s", "vllm:inter_token_latency_seconds"),
            ):
                count = counter_delta(before, after, metric + "_count")
                total = counter_delta(before, after, metric + "_sum")
                serving[key] = total / count if total is not None and count else None
            dump(output / "serving.json", serving)
        return status.returncode
    else:
        result = summarize(output, args.report, args.audits)
        print(json.dumps({k: v for k, v in result.items() if k != "rows"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
