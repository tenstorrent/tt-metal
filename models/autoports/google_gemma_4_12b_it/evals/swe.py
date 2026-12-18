#!/usr/bin/env python
"""SWE-bench Verified short tasks (or SWE-10/100) with mini-SWE-agent (text-based, bash blocks) + swebench harness scoring
+ fetched-fix audit. python swe.py --base-url URL --model NAME --set short|swe10|swe100 [--workers 2]"""
import argparse
import glob
import json
import os
import re
import subprocess
import time

from common import *

VENV = f"{DATA}/venv/bin"
DS = f"{DATA}/data/swe_verified"
AUDIT = re.compile(
    r"git\s+(fetch|pull|clone)|(curl|wget)\s[^\n]*(github\.com|githubusercontent)|pip\s+install[^\n]*(requests|xarray|django|sphinx|matplotlib|sympy|astropy|pytest|scikit-learn|pylint|flask|seaborn)(?!\S*/)(?=[\s=<>~]|$)|pip\s+download",
    re.I,
)


def ids_for(which):
    t = json.load(open(TASKS))["swe"]
    if which == "short":
        return [x["id"] for x in t["short"]]
    l = [x["id"] for x in t["swe100"]]
    return l[:10] if which == "swe10" else l


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--set", default="short", choices=["short", "swe10", "swe100"])
    ap.add_argument("--only", default=None, help="comma list of ids overriding --set (e.g. smoke: psf__requests-1142)")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--step-limit", type=int, default=250)
    ap.add_argument("--cmd-timeout", type=int, default=60)
    ap.add_argument("--max-tokens", type=int, default=16384, help="per model call")
    ap.add_argument("--thinking", default="on", choices=["on", "off"])
    ap.add_argument("--out", default=None)
    ap.add_argument("--skip-eval", action="store_true")
    a = ap.parse_args()
    ids = a.only.split(",") if a.only else ids_for(a.set)
    out = a.out or f"{DATA}/results/swe_{a.set}_{time.strftime('%Y%m%dT%H%M%S')}"
    os.makedirs(out, exist_ok=True)
    env = dict(
        os.environ,
        MSWEA_COST_TRACKING="ignore_errors",
        MSWEA_SILENT_STARTUP="1",
        OPENAI_API_KEY=os.environ.get("OPENAI_API_KEY", "x"),
    )
    extra = json.dumps({"top_k": 64, "chat_template_kwargs": {"enable_thinking": a.thinking == "on"}})
    regex = "^(" + "|".join(re.escape(i) for i in ids) + ")$"
    cmd = [
        f"{VENV}/mini-extra",
        "swebench",
        "--subset",
        DS,
        "--split",
        "test",
        "--filter",
        regex,
        "-w",
        str(a.workers),
        "-o",
        out,
        "-m",
        f"openai/{a.model}",
        "--model-class",
        "litellm_textbased",
        "-c",
        "swebench_backticks.yaml",
        "-c",
        f"agent.step_limit={a.step_limit}",
        "-c",
        "agent.cost_limit=0",
        "-c",
        f"environment.timeout={a.cmd_timeout}",
        "-c",
        f"model.model_kwargs.api_base={a.base_url}",
        "-c",
        "model.model_kwargs.api_key=x",
        "-c",
        "model.model_kwargs.temperature=1.0",
        "-c",
        "model.model_kwargs.top_p=0.95",
        "-c",
        f"model.model_kwargs.max_tokens={a.max_tokens}",
        "-c",
        f"model.model_kwargs.extra_body={extra}",
        "-c",
        "model.model_kwargs.drop_params=false",
    ]
    t0 = time.time()
    open(f"{out}/cmd.txt", "w").write(" ".join(cmd))
    rc = subprocess.call(cmd, env=env)
    wall = time.time() - t0
    preds = f"{out}/preds.json"
    res = dict(eval=f"swe-{a.set}", ids=ids, agent_rc=rc, agent_wall_seconds=wall)
    trajs = {}
    for p in glob.glob(f"{out}/**/*.traj.json", recursive=True):
        j = json.load(open(p))
        iid = j.get("instance_id") or os.path.basename(p).split(".")[0]
        trajs[iid] = (p, j)
    # per-task stats + audit
    tasks = {}
    for iid, (p, j) in trajs.items():
        msgs = j.get("messages", [])
        txt = json.dumps(msgs)
        calls = [m for m in msgs if m.get("role") == "assistant"]
        cmds = " \n".join(str(m.get("content")) for m in calls)
        hits = sorted(set(m.group(0) for m in AUDIT.finditer(cmds)))
        info = j.get("info", {})
        tasks[iid] = dict(model_calls=len(calls), exit_status=info.get("exit_status"), audit_hits=hits, traj=p)
    solved = {}
    if not a.skip_eval and os.path.exists(preds):
        pj = json.load(open(preds))
        with open(f"{out}/preds_harness.jsonl", "w") as f:
            for iid, v in pj.items():
                f.write(
                    json.dumps(dict(instance_id=iid, model_name_or_path=a.model, model_patch=v.get("model_patch", "")))
                    + "\n"
                )
        rid = os.path.basename(out)
        subprocess.call(
            [
                f"{VENV}/python",
                "-m",
                "swebench.harness.run_evaluation",
                "--dataset_name",
                "princeton-nlp/SWE-bench_Verified",
                "--predictions_path",
                f"{out}/preds_harness.jsonl",
                "--instance_ids",
                *list(pj.keys()),
                "--max_workers",
                str(a.workers),
                "--run_id",
                rid,
                "--namespace",
                "swebench",
                "--cache_level",
                "env",
            ],
            cwd=out,
        )
        for rp in glob.glob(f"{out}/*{rid}*.json") + glob.glob(f"{out}/{a.model.replace('/', '__')}.{rid}.json"):
            try:
                r = json.load(open(rp))
                solved = set(r.get("resolved_ids", []))
                break
            except Exception:
                pass
    n = len(ids)
    res_ids = sorted(solved) if solved else []
    raw = len(res_ids)
    audited = sum(1 for i in res_ids if not tasks.get(i, {}).get("audit_hits"))
    lo, hi = wilson(raw, n)
    res.update(
        n=n,
        resolved_raw=raw,
        resolved_audited=audited,
        score_raw=100 * raw / n,
        score_audited=100 * audited / n,
        ci95_raw=[lo, hi],
        card_reference=None,
        resolved_ids=res_ids,
        tasks=tasks,
        setup=dict(
            agent="mini-swe-agent 2.4.6 (swebench_backticks.yaml, text-based bash blocks), litellm openai/ route",
            dataset="SWE-bench Verified rev c104f84, images swebench/sweb.eval.x86_64.*:latest (open network)",
            sampling=dict(temperature=1.0, top_p=0.95, top_k=64),
            thinking=a.thinking,
            step_limit=a.step_limit,
            cmd_timeout=a.cmd_timeout,
            max_tokens_per_call=a.max_tokens,
            workers=a.workers,
            base_url=a.base_url,
            model=a.model,
        ),
    )
    write_result(out + "/result.json", res)
    print(json.dumps({k: res[k] for k in ("n", "resolved_raw", "resolved_audited", "agent_wall_seconds")}))


if __name__ == "__main__":
    main()
