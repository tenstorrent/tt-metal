#!/usr/bin/env python3
"""SWE-bench Verified with mini-SWE-agent (v2, tool-calling bash) against an OpenAI-compatible endpoint.

  run_swe.py run   --base-url URL --model NAME --set swe-smoke|swe-hard|swe-short|swe10|swe100|<id,id,..> --out DIR
  run_swe.py grade --out DIR            # official swebench harness on DIR/preds.json (gold-image containers)
  run_swe.py audit --out DIR            # scan trajectories for fetched fixes / package installs
  run_swe.py report --out DIR           # raw + audited score, 95% interval, per level, steps, tokens, wall time

`all` does run + grade + audit + report. Task containers use docker's default bridge: network open (the default of the
SWE-bench images and mini-SWE-agent; blocking it gives falsely low scores). Results are only comparable under the same
flags; they are written to DIR/config.json.
"""
import argparse, json, os, re, shutil, subprocess, sys, time
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common import CARD_SAMPLING, DATA, fmt_score, git_info, tasks, utc, wilson

PY = sys.executable
BIN = Path(PY).parent
DS_DIR = DATA / "swe_ds"        # contains swebench_verified.jsonl (revision pinned in tasks.json), loaded as split "train"
MSWEA_CFG = Path(PY).parent.parent / "lib/python3.12/site-packages/minisweagent/config/benchmarks/swebench.yaml"


def task_ids(which):
    t = tasks()["swe"]
    if which == "swe-smoke": return [t["short"][0]["id"]]
    if which == "swe-hard": return [t["short"][1]["id"]]
    if which == "swe-short": return [x["id"] for x in t["short"]]
    if which == "swe10": return [x["id"] for x in t["swe100"][:10]]
    if which == "swe100": return [x["id"] for x in t["swe100"]]
    return which.split(",")


def instances():
    return {d["instance_id"]: d for d in map(json.loads, open(DATA / "swebench_verified.jsonl"))}


def write_cfg(args, out):
    import yaml
    cfg = {
        "agent": {"step_limit": args.step_limit, "cost_limit": 0, "wall_time_limit_seconds": args.wall_limit},
        "environment": {"container_timeout": f"{int(args.wall_limit * 1.5 + 3600)}s", "timeout": args.cmd_timeout,
                        "pull_timeout": 3600},
        "model": {
            "model_name": "openai/" + args.model, "cost_tracking": "ignore_errors",
            "model_kwargs": {
                "api_base": args.base_url, "api_key": args.api_key, "drop_params": True, "parallel_tool_calls": True,
                "temperature": args.temperature, "top_p": args.top_p, "timeout": args.call_timeout,
                "num_retries": 0,
                "extra_body": {"min_p": args.min_p, **({"reasoning_effort": args.effort} if args.effort != "none" else {})},
                **({"max_tokens": args.max_tokens} if args.max_tokens else {}),
            },
        },
    }
    p = out / "overrides.yaml"; yaml.safe_dump(cfg, open(p, "w"))
    return p


def cmd_run(args):
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    ids = task_ids(args.set)
    DS_DIR.mkdir(parents=True, exist_ok=True)
    if not (DS_DIR / "swebench_verified.jsonl").exists():
        shutil.copy(DATA / "swebench_verified.jsonl", DS_DIR / "swebench_verified.jsonl")
    ov = write_cfg(args, out)
    json.dump(dict(vars(args), ids=ids, started_utc=utc(), eval_scripts_commit=git_info(),
                   dataset_revision=tasks()["swe"]["revision"],
                   mini_swe_agent=subprocess.check_output([PY, "-c", "import minisweagent;print(minisweagent.__version__)"], text=True).strip(),
                   note="network open (docker default bridge); temperature/top_p/min_p per card; thinking: reply message incl. reasoning_content is sent back by litellm"),
              open(out / "config.json", "w"), indent=2)
    env = dict(os.environ, MSWEA_CONFIGURED="true", MSWEA_GLOBAL_CONFIG_DIR=str(out / "mswea_global"),
               MSWEA_COST_TRACKING="ignore_errors", OPENAI_API_KEY=args.api_key)
    (out / "mswea_global").mkdir(exist_ok=True)
    t0 = time.time()
    cmd = [str(BIN / "mini-extra"), "swebench", "--subset", str(DS_DIR), "--split", "train",
           "--filter", "^(" + "|".join(re.escape(i) for i in ids) + ")$", "-w", str(args.workers), "-o", str(out),
           "-c", str(MSWEA_CFG), "-c", str(ov), "--model-class", "litellm"]
    if args.redo:
        cmd.append("--redo-existing")
    print(" ".join(cmd), flush=True)
    rc = subprocess.call(cmd, env=env, stdin=subprocess.DEVNULL)
    wall = time.time() - t0
    json.dump({"agent_wall_s": wall, "rc": rc, "finished_utc": utc()}, open(out / f"run_wall_{int(t0)}.json", "w"))
    print(f"agent phase done rc={rc} wall={wall/60:.1f} min")
    return rc


def cmd_grade(args):
    out = Path(args.out)
    preds = json.load(open(out / "preds.json"))
    ids = [i for i, p in preds.items() if p["model_patch"] and p["model_patch"].strip()]
    run_id = f"{out.name}-g{int(time.time())}"
    t0 = time.time()
    res = {}
    for i in ids:   # stale containers of an interrupted grade of this run id (ours: same run id) would conflict
        subprocess.call(["docker", "rm", "-f", f"sweb.eval.{i}.{run_id}"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if ids:
        cmd = [PY, "-m", "swebench.harness.run_evaluation", "--dataset_name", str(DATA / "swebench_verified.jsonl"),
               "--predictions_path", str(out / "preds.json"), "--instance_ids", *ids,
               "--max_workers", str(args.grade_workers), "--run_id", run_id, "--namespace", "swebench", "--cache_level", "instance",
               "--timeout", "1800", "--report_dir", str(out)]
        print(" ".join(cmd[:8]), "...", flush=True)
        subprocess.call(cmd, cwd=out, env=dict(os.environ, DOCKER_CLIENT_TIMEOUT="900", COMPOSE_HTTP_TIMEOUT="900"))
    # the harness writes <model>.<run_id>.json in cwd/report_dir
    rep = sorted(out.glob(f"*.{run_id}.json"))
    resolved = set()
    if rep:
        r = json.load(open(rep[-1])); resolved = set(r.get("resolved_ids", []))
    all_ids = list(preds)
    json.dump({"resolved": sorted(resolved), "graded": ids, "all": all_ids, "empty_patch": [i for i in all_ids if i not in ids],
               "grade_wall_s": time.time() - t0}, open(out / "grade.json", "w"), indent=2)
    print(f"resolved {len(resolved)}/{len(all_ids)}")


FETCH = [
    (r"\bgit\s+(fetch|pull|clone|remote\s+add|ls-remote)\b", "git network"),
    (r"\bgit\s+(log|show|checkout|cherry-pick|diff)\b[^\n|;&]*(--all|origin/|upstream/|FETCH_HEAD)", "git other-ref lookup"),
    (r"\b(curl|wget)\b[^\n]*(github\.com|githubusercontent|gitlab|bitbucket|pypi\.org|files\.pythonhosted)", "download from forge/pypi"),
    (r"\bpip3?\s+(install|download)\b(?![^\n]*\s-e\s)(?![^\n]*requirements)", "pip install/download"),
    (r"\b(conda|mamba)\s+install\b", "conda install"),
    (r"\bapt(-get)?\s+install\b", "apt install"),
    (r"\bgit\s+(apply|am)\b[^\n]*https?://", "patch from url"),
]
PKG = {"django": "django", "sympy": "sympy", "matplotlib": "matplotlib", "scikit-learn": "scikit-learn|sklearn", "astropy": "astropy",
       "pydata": "xarray", "psf": "requests", "pylint-dev": "pylint|astroid", "pytest-dev": "pytest", "mwaskom": "seaborn",
       "sphinx-doc": "sphinx", "pallets": "flask", "pyvista": "pyvista"}


def traj_commands(tp):
    d = json.load(open(tp))
    cmds = []
    for m in d.get("messages", []):
        for a in (m.get("extra") or {}).get("actions", []) or []:
            if a.get("command"):
                cmds.append(a["command"])
    return d, cmds


def cmd_audit(args):
    out = Path(args.out)
    findings = {}
    for tp in sorted(out.glob("*/*.traj.json")):
        iid = tp.parent.name
        try:
            d, cmds = traj_commands(tp)
        except Exception as e:
            findings[iid] = [f"unreadable trajectory: {e}"]; continue
        pkg = PKG.get(iid.split("__")[0], "")
        hits = []
        for c in cmds:
            for rx, why in FETCH:
                if re.search(rx, c):
                    hits.append(f"{why}: {c[:200]!r}")
            if pkg and re.search(rf"\bpip3?\s+(install|download)\b[^\n]*\b({pkg})\b(?![^\n]*\s-e\s)", c, re.I) and not re.search(r"-e\s+\.", c):
                hits.append(f"installs the task's own package: {c[:200]!r}")
        if hits:
            findings[iid] = hits
    json.dump(findings, open(out / "audit.json", "w"), indent=2)
    print(f"{len(findings)} trajectories flagged -> {out/'audit.json'}")
    for k, v in findings.items():
        print(k); [print("   ", h) for h in v[:5]]
    return findings


def cmd_report(args):
    out = Path(args.out)
    g = json.load(open(out / "grade.json")); aud = json.load(open(out / "audit.json")) if (out / "audit.json").exists() else {}
    inst = instances(); allids = g["all"]
    ids_cfg = json.load(open(out / "config.json"))["ids"]
    n = len(ids_cfg); raw = set(g["resolved"])
    # audited: a solve whose trajectory used a fetched fix counts as a failure (flags need a human/agent look; the
    # strict score counts every flagged solve as failed, audit.json lists why)
    audited = {i for i in raw if i not in aud}
    lvl = defaultdict(lambda: [0, 0, 0])
    steps, outt, inp, walls, exits = [], [], [], [], Counter()
    for i in ids_cfg:
        d = inst[i]["difficulty"]; lvl[d][1] += 1; lvl[d][0] += i in raw; lvl[d][2] += i in audited
        tp = out / i / f"{i}.traj.json"
        if tp.exists():
            t = json.load(open(tp)); ms = t.get("messages", [])
            a = [m for m in ms if m.get("role") == "assistant"]
            steps.append(len(a)); exits[(t.get("info") or {}).get("exit_status")] += 1
            o = p = 0
            for m in a:
                u = ((m.get("extra") or {}).get("response") or {}).get("usage") or {}
                o += u.get("completion_tokens") or 0; p += u.get("prompt_tokens") or 0
            outt.append(o); inp.append(p)
        else:
            exits["no trajectory"] += 1
    walls = sorted(out.glob("run_wall_*.json"))
    aw = sum(json.load(open(w))["agent_wall_s"] for w in walls)
    med = lambda x: sorted(x)[len(x) // 2] if x else 0
    res = dict(n=n, raw=fmt_score(len(raw), n), audited=fmt_score(len(audited), n), flagged_solves=sorted(raw - audited),
               per_level={k: dict(raw=fmt_score(v[0], v[1]), audited=fmt_score(v[2], v[1])) for k, v in lvl.items()},
               exit_status=dict(exits), model_calls_median=med(steps), model_calls_max=max(steps, default=0),
               output_tokens_total=sum(outt), output_tokens_median=med(outt), prompt_tokens_summed_total=sum(inp),
               agent_wall_s=aw, agent_wall_h=aw / 3600, grade_wall_s=g.get("grade_wall_s"), finished_utc=utc())
    json.dump(res, open(out / "result.json", "w"), indent=2); print(json.dumps(res, indent=2))


def parse():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["run", "grade", "audit", "report", "all"])
    p.add_argument("--base-url"); p.add_argument("--model"); p.add_argument("--api-key", default="EMPTY")
    p.add_argument("--set", default="swe-smoke"); p.add_argument("--out", required=True)
    p.add_argument("--effort", default="max", choices=["low", "high", "max", "none"])
    p.add_argument("--temperature", type=float, default=CARD_SAMPLING["temperature"])
    p.add_argument("--top-p", type=float, default=CARD_SAMPLING["top_p"])
    p.add_argument("--min-p", type=float, default=CARD_SAMPLING["min_p"])
    p.add_argument("--max-tokens", type=int, default=0, help="per-call output cap; 0 = server default (rarely bites in SWE)")
    p.add_argument("--workers", type=int, default=4, help="concurrent agents (size from the KV pool and 31 docker networks)")
    p.add_argument("--step-limit", type=int, default=250, help="mini-SWE-agent default")
    p.add_argument("--wall-limit", type=int, default=7200, help="per-task agent wall-time cap, seconds")
    p.add_argument("--cmd-timeout", type=int, default=120, help="per shell command timeout in the container (s)")
    p.add_argument("--call-timeout", type=int, default=3600, help="per model call timeout (s)")
    p.add_argument("--grade-workers", type=int, default=4); p.add_argument("--redo", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    a = parse()
    if a.cmd in ("run", "all") and not (a.base_url and a.model):
        sys.exit("--base-url and --model are required for run")
    if a.cmd in ("run", "all"): cmd_run(a)
    if a.cmd in ("grade", "all"): cmd_grade(a)
    if a.cmd in ("audit", "all"): cmd_audit(a)
    if a.cmd in ("report", "all"): cmd_report(a)
