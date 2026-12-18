#!/usr/bin/env python3
"""Run mini-SWE-agent on SWE-bench Verified tasks against an OpenAI endpoint, then verify and audit.

  swe_run.py --endpoint http://127.0.0.1:8000/v1 --task swe-short --out DIR [--workers 2]

Tasks: swe-short (psf__requests-1142, pydata__xarray-3993), swe10, swe100 (tasks.json), or --ids a,b.
Pins (written to DIR/swe_flags.json): mini-SWE-agent version, config (tool-calling bash agent), the card's
sampling, step limit, per-instance wall limit, per-command timeout, open network (docker default bridge),
the local image tags and ids. After the agent runs: swe_verify.py (SWE-bench harness 4.1.0) and swe_audit.py.
Run with any python; it calls the swe venv (EVALS_WORK/venvs/swe).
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
from swe_verify import image_info, image_name  # noqa: E402

VENV = common.WORK / "venvs" / "swe"
DATASET_DIR = common.WORK / "data" / "swe_verified_c104f840"


def task_ids(task: str, ids: str | None) -> list[str]:
    if ids:
        return ids.split(",")
    t = common.load_tasks_json()["swe"]
    if task == "swe-short":
        return [x["id"] for x in t["short"]]
    sw = [x["id"] for x in t["swe100"]]
    return {"swe10": sw[:10], "swe100": sw, "swe-easy": [t["short"][0]["id"]], "swe-hard": [t["short"][1]["id"]]}[task]


def write_config(a, out: Path) -> Path:
    import yaml  # PyYAML is in the swe venv; run this file with it, or fall back to JSON-as-YAML

    cfg = {
        "agent": {
            "step_limit": a.step_limit,
            "cost_limit": 0,  # local model: no cost; limits are steps and wall time
            "wall_time_limit_seconds": a.wall_limit,
        },
        "environment": {
            "environment_class": "docker",
            "cwd": "/testbed",
            "timeout": a.command_timeout,
            "container_timeout": f"{a.wall_limit + 1800}s",
            "run_args": ["--rm"],  # default docker bridge network: open internet, as the SWE-bench images and mini do
        },
        "model": {
            "model_name": f"openai/{a.model}",
            "cost_tracking": "ignore_errors",
            "model_kwargs": {
                "api_base": common.endpoint_base(a.endpoint),
                "api_key": common.api_key(),
                "temperature": a.temperature,
                "top_p": a.top_p,
                "max_tokens": a.max_tokens,
                "timeout": a.request_timeout,
                "drop_params": True,
                "extra_body": {
                    "top_k": a.top_k,
                    "chat_template_kwargs": common.THINKING_ON if a.thinking else common.THINKING_OFF,
                },
            },
        },
    }
    p = out / "swe_config.yaml"
    p.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return p


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--endpoint", required=True)
    ap.add_argument("--model", default=common.SERVED_MODEL_NAME)
    ap.add_argument("--task", default="swe-short", choices=["swe-short", "swe-easy", "swe-hard", "swe10", "swe100"])
    ap.add_argument("--ids")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--step-limit", type=int, default=250)
    ap.add_argument("--wall-limit", type=int, default=3 * 3600, help="agent wall seconds per instance")
    ap.add_argument("--command-timeout", type=int, default=60, help="seconds per shell command (mini default)")
    ap.add_argument("--request-timeout", type=int, default=3600)
    ap.add_argument("--max-tokens", type=int, default=32768, help="output cap per model call (the card states none)")
    ap.add_argument("--temperature", type=float, default=common.CARD_SAMPLING["temperature"])
    ap.add_argument("--top-p", type=float, default=common.CARD_SAMPLING["top_p"])
    ap.add_argument("--top-k", type=int, default=common.CARD_SAMPLING["top_k"])
    ap.add_argument("--thinking", type=int, default=1)
    ap.add_argument(
        "--keep-reasoning",
        type=int,
        default=1,
        help="send the model's earlier thinking back (card: kept within a turn)",
    )
    ap.add_argument("--verify-workers", type=int, default=2)
    ap.add_argument("--no-verify", action="store_true")
    a = ap.parse_args(argv)
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    ids = task_ids(a.task, a.ids)
    py = str(VENV / "bin" / "python")
    if Path(sys.prefix).resolve() != VENV.resolve():
        return subprocess.call([py, __file__, *(argv if argv is not None else sys.argv[1:])])
    cfgp = write_config(a, out)
    import minisweagent

    flags = {
        "when": common.now_utc(),
        "args": vars(a),
        "task_ids": ids,
        "mini_swe_agent": minisweagent.__version__,
        "agent_config_file": "minisweagent/config/benchmarks/swebench.yaml + " + str(cfgp),
        "dataset": "princeton-nlp/SWE-bench_Verified @ c104f840cc67f8b6eec6f759ebc8b2693d585d4a (split test)",
        "images": {i: image_info(image_name(i)) for i in ids},
        "network": "open (docker default bridge)",
    }
    (out / "swe_flags.json").write_text(json.dumps(flags, indent=1))
    env = dict(
        os.environ,
        MSWEA_GLOBAL_CONFIG_DIR=str(common.WORK / "mswea_cfg"),
        MSWEA_COST_TRACKING="ignore_errors",
        MSWEA_SILENT_STARTUP="1",
        KEEP_REASONING=str(a.keep_reasoning),
        PYTHONPATH=str(Path(__file__).resolve().parent),
        HF_HOME=os.environ.get("HF_HOME", "/home/ttuser/bringup-gemma4-12b-p150/hf"),
    )
    (common.WORK / "mswea_cfg").mkdir(exist_ok=True)
    cmd = [
        str(VENV / "bin" / "mini-extra"),
        "swebench",
        "--subset",
        str(DATASET_DIR),
        "--split",
        "test",
        "--filter",
        "^(" + "|".join(ids) + ")$",
        "-w",
        str(a.workers),
        "-o",
        str(out / "agent"),
        "-c",
        "swebench.yaml",
        "-c",
        str(cfgp),
        "--model-class",
        "swe_model.GemmaLitellmModel",
    ]
    print(" ".join(cmd), flush=True)
    rc = subprocess.call(cmd, env=env)
    preds = out / "agent" / "preds.json"
    if a.no_verify or not preds.exists():
        return rc
    rc2 = subprocess.call(
        [
            py,
            str(Path(__file__).parent / "swe_verify.py"),
            "--preds",
            str(preds),
            "--out",
            str(out / "verify"),
            "--max-workers",
            str(a.verify_workers),
        ]
    )
    rc3 = subprocess.call(
        [
            py,
            str(Path(__file__).parent / "swe_audit.py"),
            str(out / "agent"),
            "--verify",
            str(out / "verify" / "verify.json"),
            "--out",
            str(out / "audit.json"),
        ]
    )
    return rc or rc2 or rc3


if __name__ == "__main__":
    sys.exit(main())
