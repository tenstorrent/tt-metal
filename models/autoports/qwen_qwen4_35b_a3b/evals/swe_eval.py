#!/usr/bin/env python3
"""SWE-bench Verified with mini-SWE-agent (v2, bash tool calls, official swebench.yaml prompt) against an
OpenAI-compatible endpoint, graded with the swebench harness, then scanned and fetch-audited.

  swe_eval.py --tasks {smoke|hard|short|swe10|swe100} --model NAME --out DIR [--workers N]

Steps (all by default; --steps run,grade,report to select): run agents -> grade preds.json with
swebench.harness.run_evaluation (instance images swebench/sweb.eval.x86_64.*:latest, built Aug 2026, after v4.1.0)
-> swe_scan.py + fetch_audit.py -> report.json (raw and audited score, Wilson 95%).
The card publishes no SWE-bench Verified setup (see REFERENCE.md); defaults are mini-SWE-agent's own: step limit
250, 60 s per command, open network (docker default bridge), plus a wall-time limit recorded in flags.json.
Sampling is the card's thinking-mode set; reasoning_effort=high and preserve_thinking go in chat_template_kwargs.
"""
import argparse
import json
import os
import subprocess
import sys

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from tasks_util import pin, swe_ids, swe_image

DATA = "/home/ubuntu/bringup/evals/data"
VENV_BIN = os.path.dirname(sys.executable)
GRADE_PY = os.environ.get(
    "GRADE_PY", "/home/ubuntu/bringup/grade_env/bin/python"
)  # swebench==4.1.0 (5.x wants a newer dataset schema)
DS_REV = "c104f840cc67f8b6eec6f759ebc8b2693d585d4a"


def export_dataset():
    """Pinned-revision SWE-bench Verified as local parquet dir (for mini) and jsonl (for the grader)."""
    d = os.path.join(DATA, "swe_verified_" + DS_REV[:8])
    if not os.path.exists(os.path.join(d, "train-00000.parquet")):
        from datasets import load_dataset

        ds = load_dataset("princeton-nlp/SWE-bench_Verified", split="test", revision=DS_REV)
        os.makedirs(d, exist_ok=True)
        ds.to_parquet(os.path.join(d, "train-00000.parquet"))
        # swebench 5.x grades with the image named in the row's "image" field; the pinned dataset revision lacks it
        ds.map(
            lambda r: {
                "image": "swebench/sweb.eval.x86_64.%s:latest" % r["instance_id"].replace("__", "_1776_").lower()
            }
        ).to_json(d + "_test.jsonl", lines=True)
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", required=True, choices=["smoke", "hard", "short", "swe10", "swe100"])
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", required=True)
    ap.add_argument("--api-key", default="EMPTY")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--step-limit", type=int, default=250)
    ap.add_argument("--wall-time-limit", type=int, default=7200, help="seconds of agent wall time per task")
    ap.add_argument("--cmd-timeout", type=int, default=60)
    ap.add_argument(
        "--max-tokens", type=int, default=32768, help="per model call (card: up to 262144 reasoning + 131072 answer)"
    )
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--min-p", type=float, default=0.0)
    ap.add_argument("--presence-penalty", type=float, default=0.0)
    ap.add_argument("--reasoning-effort", default="high")
    ap.add_argument("--preserve-thinking", type=lambda s: s.lower() != "false", default=True)
    ap.add_argument("--request-timeout", type=int, default=3600)
    ap.add_argument(
        "--network", default="open", choices=["open"], help="task containers use docker's default bridge (open)"
    )
    ap.add_argument("--steps", default="run,grade,report")
    ap.add_argument("--grade-workers", type=int, default=4)
    a = ap.parse_args()
    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    ids = swe_ids(a.tasks)
    ds = export_dataset()
    cfg = {
        "agent": {"step_limit": a.step_limit, "cost_limit": 0, "wall_time_limit_seconds": a.wall_time_limit},
        "environment": {
            "timeout": a.cmd_timeout,
            "container_timeout": "%ds" % (a.wall_time_limit + 3600),
            "pull_timeout": 1800,
        },
        "model": {
            "model_name": "openai/" + a.model,
            "cost_tracking": "ignore_errors",
            "model_kwargs": {
                "api_base": a.base_url,
                "api_key": a.api_key,
                "temperature": a.temperature,
                "top_p": a.top_p,
                "max_tokens": a.max_tokens,
                "presence_penalty": a.presence_penalty,
                "timeout": a.request_timeout,
                "drop_params": False,
                "parallel_tool_calls": True,
                "extra_body": {
                    "top_k": a.top_k,
                    "min_p": a.min_p,
                    "chat_template_kwargs": {
                        "reasoning_effort": a.reasoning_effort,
                        "preserve_thinking": a.preserve_thinking,
                    },
                },
            },
        },
    }
    cfgp = os.path.join(out, "override.yaml")
    yaml.safe_dump(cfg, open(cfgp, "w"))
    pin(
        os.path.join(out, "flags.json"),
        vars(a),
        dict(
            task_ids=ids,
            override_config=cfg,
            dataset_revision=DS_REV,
            image_tags={i: swe_image(i) for i in ids},
            network="open (docker default bridge; no network flags)",
        ),
    )
    steps = a.steps.split(",")
    env = dict(os.environ, MSWEA_COST_TRACKING="ignore_errors", MSWEA_SILENT_STARTUP="1", LITELLM_LOG="ERROR")
    if "run" in steps:
        from minisweagent.config import builtin_config_dir

        flt = "^(" + "|".join(ids) + ")$"
        cmd = [
            os.path.join(VENV_BIN, "mini-extra"),
            "swebench",
            "--subset",
            ds,
            "--split",
            "train",
            "--filter",
            flt,
            "-w",
            str(a.workers),
            "-o",
            os.path.join(out, "agent"),
            "-c",
            str(builtin_config_dir / "benchmarks" / "swebench.yaml"),
            "-c",
            cfgp,
        ]
        print(" ".join(cmd), flush=True)
        subprocess.run(cmd, env=env, check=False)
    preds = os.path.join(out, "agent", "preds.json")
    if "grade" in steps:
        if not os.path.exists(preds):
            sys.exit("no preds.json")
        P = json.load(open(preds))
        pl = os.path.join(out, "preds_for_grading.json")
        json.dump([dict(v, model_name_or_path="run") for v in P.values()], open(pl, "w"))
        cmd = [
            GRADE_PY,
            "-m",
            "swebench.harness.run_evaluation",
            "--dataset_name",
            ds + "_test.jsonl",
            "--predictions_path",
            pl,
            "--max_workers",
            str(a.grade_workers),
            "--run_id",
            "grade",
            "--namespace",
            "swebench",
            "--instance_image_tag",
            "latest",
            "--env_image_tag",
            "latest",
            "--cache_level",
            "instance",
            "--timeout",
            "1800",
            "--instance_ids",
            *list(P.keys()),
            "--report_dir",
            out,
        ]
        subprocess.run(cmd, cwd=out, env=env, check=False)
    if "report" in steps:
        subprocess.run([sys.executable, os.path.join(HERE, "swe_report.py"), "--run", out], check=False)


if __name__ == "__main__":
    main()
