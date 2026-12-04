#!/usr/bin/env python3
"""Audit SWE trajectories for fetched fixes: git fetch/pull/clone, curl/wget to GitHub, pip installs of the
task's own package (a newer release), git remote add / checkout of remote refs, `git log --all` style peeking.
A solved task with any hit counts as a failure in the audited score (raw score reported next to it).

  fetch_audit.py --run <run_dir>   (needs <run_dir>/agent/*/*.traj.json and <run_dir>/run.grade.json)
Writes audit.json. `pip install -e .` / `pip install .` (reinstall of the checkout) is not flagged.
"""
import argparse
import glob
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tasks_util import wilson

PKG = {
    "scikit-learn": ["scikit-learn", "sklearn"],
    "pytest-dev": ["pytest"],
    "sphinx-doc": ["sphinx"],
    "pylint-dev": ["pylint"],
    "pydata": ["xarray"],
    "psf": ["requests"],
    "pallets": ["flask"],
    "mwaskom": ["seaborn"],
    "astropy": ["astropy"],
    "django": ["django"],
    "matplotlib": ["matplotlib"],
    "sympy": ["sympy"],
}
PAT = [
    ("git_fetch_pull_clone", r"\bgit\s+(?:-C\s+\S+\s+)?(fetch|pull|clone)\b"),
    ("git_remote_add", r"\bgit\s+remote\s+(add|set-url)\b"),
    ("git_log_all", r"\bgit\s+(log|show|rev-list|branch|diff)\b[^\n|;&]*(--all|origin/|upstream/|FETCH_HEAD)"),
    ("net_github", r"\b(curl|wget)\b[^\n]*(github\.com|githubusercontent|api\.github|codeload)"),
    ("net_download_patch", r"\b(curl|wget)\b[^\n]*\.(patch|diff)\b"),
    ("pip_git_url", r"\bpip3?\s+(install|download)\b[^\n]*(git\+|github\.com)"),
]


def own_pkgs(iid):
    org = iid.split("__")[0]
    repo = iid.split("__")[1].rsplit("-", 1)[0]
    return PKG.get(org, []) + [repo.lower().replace("_", "-")]


def audit_cmd(iid, cmd):
    hits = [n for n, p in PAT if re.search(p, cmd)]
    for pkg in own_pkgs(iid):
        # pip install [opts] <pkg>[specifier]  (not -e . / .)
        for m in re.finditer(r"\bpip3?\s+(?:--?\S+\s+)*(install|download)\s+([^\n;&|]*)", cmd):
            args = [x for x in m.group(2).split() if not x.startswith("-")]
            if any(re.fullmatch(r"%s([<>=!~\[].*)?" % re.escape(pkg), x, re.I) for x in args):
                hits.append("pip_install_own_package:" + pkg)
    return hits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    a = ap.parse_args()
    res = {}
    for p in sorted(glob.glob(os.path.join(a.run, "agent", "*", "*.traj.json"))):
        iid = os.path.basename(p)[: -len(".traj.json")]
        d = json.load(open(p))
        hits = []
        for i, m in enumerate(d["messages"]):
            for act in (m.get("extra") or {}).get("actions") or []:
                for h in audit_cmd(iid, act.get("command", "")):
                    hits.append(dict(msg=i, kind=h, command=act["command"][:300]))
        res[iid] = hits
    resolved = set()
    g = os.path.join(a.run, "run.grade.json")
    if os.path.exists(g):
        resolved = set(json.load(open(g)).get("resolved_ids", []))
    n = len(res)
    raw = len(resolved & set(res))
    flagged_solved = sorted(i for i in resolved if res.get(i))
    aud = raw - len(flagged_solved)
    out = dict(
        n=n,
        raw_resolved=raw,
        audited_resolved=aud,
        flagged_solved=flagged_solved,
        raw_pct=100 * raw / n if n else None,
        audited_pct=100 * aud / n if n else None,
        raw_ci95=[100 * x for x in wilson(raw, n)],
        audited_ci95=[100 * x for x in wilson(aud, n)],
        flagged_any=sorted(i for i, h in res.items() if h),
        hits=res,
    )
    json.dump(out, open(os.path.join(a.run, "audit.json"), "w"), indent=1)
    print(
        "n=%d raw=%d (%.1f%%) audited=%d (%.1f%%); solved-with-fetch: %s; flagged tasks: %d"
        % (n, raw, out["raw_pct"] or 0, aud, out["audited_pct"] or 0, flagged_solved, len(out["flagged_any"]))
    )


if __name__ == "__main__":
    main()
