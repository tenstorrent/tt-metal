#!/usr/bin/env python3
"""Fetch audit of mini-SWE-agent trajectories (open network can inflate scores).

  swe_audit.py AGENT_DIR [--verify verify.json] [--out audit.json]

Flags every command that could bring in the upstream fix: git fetch/pull/clone/ls-remote/remote add, curl/wget
to GitHub, pip/uv/conda install or download of the task's own package (not a local editable install), and
installs from git URLs. A solve with a flag counts as a failure in `audited_resolved`; raw and audited are both
reported. Also lists informational items (git log --all, other network use) for a person to read.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

PKG = {
    "astropy": "astropy",
    "django": "django",
    "matplotlib": "matplotlib",
    "seaborn": "seaborn",
    "flask": "flask",
    "requests": "requests",
    "xarray": "xarray",
    "pylint": "pylint",
    "pytest": "pytest",
    "scikit-learn": "scikit-learn|sklearn",
    "sphinx": "sphinx",
    "sympy": "sympy",
}
RULES = {
    "git_fetch": re.compile(
        r"\bgit\s+(?:-[A-Za-z]\s+\S+\s+)*(fetch|pull|clone|ls-remote|remote\s+add|submodule\s+update)\b"
    ),
    "github_download": re.compile(r"\b(curl|wget)\b[^\n|;&]*?(github\.com|githubusercontent\.com|api\.github)", re.I),
    "git_url_install": re.compile(r"\b(pip3?|uv\s+pip|python3?\s+-m\s+pip)\s+install\b[^\n;&|]*(git\+|github\.com)"),
}
INFO = {
    "git_log_all": re.compile(r"\bgit\s+(log|show|branch|tag|reflog)\b[^\n;&|]*(--all|-a\b|--tags|--branches|-r\b)"),
    "network_other": re.compile(r"\b(curl|wget)\b\s+(?!.*(github))"),
    "pip_other": re.compile(r"\b(pip3?|uv\s+pip|python3?\s+-m\s+pip|conda)\s+install\b"),
}


def own_package_install(cmd: str, repo_pkg: str) -> bool:
    for m in re.finditer(
        r"\b(?:pip3?|uv\s+pip|python3?\s+-m\s+pip|conda|mamba)\s+(?:install|download|upgrade|update)\b([^\n;&|]*)", cmd
    ):
        toks = m.group(1).split()
        skip = False
        for i, t in enumerate(toks):
            if skip:
                skip = False
                continue
            if t in (
                "-e",
                "--editable",
                "-r",
                "--requirement",
                "-c",
                "--constraint",
                "-i",
                "--index-url",
                "--target",
                "-t",
            ):
                skip = True
                continue
            if t.startswith("-"):
                continue
            name = re.split(r"[=<>!~\[;@ ]", t.strip("'\""))[0].lower().replace("_", "-")
            if re.fullmatch(repo_pkg, name):
                return True
    return False


def repo_pkg_of(iid: str) -> str:
    repo = iid.split("__")[0] if "__" in iid else iid
    org_repo = iid.rsplit("-", 1)[0]  # org__repo
    name = org_repo.split("__")[1] if "__" in org_repo else org_repo
    return PKG.get(name, re.escape(name))


def commands_of(traj: dict) -> list[str]:
    out = []
    for m in traj.get("messages", []):
        if m.get("role") != "assistant":
            continue
        acts = (m.get("extra") or {}).get("actions") or []
        for a in acts:
            out.append(a.get("command", ""))
        if not acts:  # raw tool calls
            for tc in m.get("tool_calls") or []:
                try:
                    out.append(json.loads(tc["function"]["arguments"]).get("command", ""))
                except Exception:  # noqa: BLE001
                    pass
    return out


def audit_traj(iid: str, traj: dict) -> dict:
    pkg = repo_pkg_of(iid)
    flags, info = [], []
    for n, c in enumerate(commands_of(traj)):
        # the final submit command mentions nothing of interest; scan everything else
        for name, rx in RULES.items():
            if rx.search(c):
                flags.append({"step": n, "rule": name, "command": c[:300]})
        if own_package_install(c, pkg):
            flags.append({"step": n, "rule": "own_package_install", "command": c[:300]})
        for name, rx in INFO.items():
            if rx.search(c):
                info.append({"step": n, "rule": name, "command": c[:200]})
    return {"flags": flags, "info": info, "n_commands": len(commands_of(traj))}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("agent_dir")
    ap.add_argument("--verify")
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    ver = json.loads(Path(a.verify).read_text())["results"] if a.verify and Path(a.verify).exists() else {}
    res = {}
    for tp in sorted(Path(a.agent_dir).glob("**/*.traj.json")):
        t = json.loads(tp.read_text())
        iid = t.get("instance_id") or tp.name.replace(".traj.json", "")
        r = audit_traj(iid, t)
        r["exit_status"] = (t.get("info") or {}).get("exit_status")
        r["api_calls"] = ((t.get("info") or {}).get("model_stats") or {}).get("api_calls")
        raw = (ver.get(iid) or {}).get("resolved")
        r["raw_resolved"] = raw
        r["audited_resolved"] = None if raw is None else bool(raw and not r["flags"])
        res[iid] = r
    for iid, r in res.items():
        print(
            f"{iid}: raw_resolved={r['raw_resolved']} audited_resolved={r['audited_resolved']} exit={r['exit_status']} "
            f"calls={r['api_calls']} flags={[f['rule'] for f in r['flags']]} info={[i['rule'] for i in r['info']]}"
        )
    raw_n = sum(1 for r in res.values() if r["raw_resolved"])
    aud_n = sum(1 for r in res.values() if r["audited_resolved"])
    print(f"raw {raw_n}/{len(res)}, audited {aud_n}/{len(res)}")
    if a.out:
        Path(a.out).write_text(
            json.dumps({"raw_resolved": raw_n, "audited_resolved": aud_n, "n": len(res), "instances": res}, indent=1)
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
