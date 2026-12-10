#!/usr/bin/env python3
"""plan1682.py <out dir> <state file> [--cases]: the next job of task 1682's chain, read from the fetched arm.json files.

Prints `ARM SKIP CLIPS EST CNEED` (`-` = empty) or `DONE <why>`. With --cases: the number of closed cases (the wake probe).
Order: A (whole warm-up) -> A2, A3 while it is cut and nothing raised (stages that ended ok are skipped; audio stays until
traces is ok, traces needs it in the same job) -> B2 (the 13 s clip) -> C (69 tables, clips b1 then b2) -> C68 only if C
failed -> B1 (top rung on the 18 tables, then the 4 s clip) -> a spare job for the 4 s clip alone (arm name A3, if unused).
"""
import json
import re
import sys
from pathlib import Path

OUT, STATE = Path(sys.argv[1]), Path(sys.argv[2])
STAGES = ("vae", "audio", "prompt", "traces")
MAXJOBS = 6


def ran():
    d = {}
    if STATE.exists():
        for line in STATE.read_text().splitlines():
            m = re.match(r"^(A|A2|A3|B1|B2|C|C68)-[0-9]+ rc=(-?[0-9]+)$", line.strip())
            if m:
                d[m.group(1)] = int(m.group(2))
    return d


def rec(arm):
    try:
        return json.loads((OUT / arm / "arm.json").read_text())
    except Exception:
        return {}


def stages(arm):  # stage -> its last record in that job
    return {s.get("stage"): s for s in rec(arm).get("stages") or [] if isinstance(s, dict)}


def _res(s):
    return str(s.get("result") or "")


def ok_in(arm):
    return {n for n, s in stages(arm).items() if _res(s) == "ok"}


def cut_in(arm):
    return [n for n, s in stages(arm).items() if _res(s) == "running" or _res(s).startswith("cut")]


def clip_failed(arm):
    for c in rec(arm).get("clips") or []:
        for t in c.get("tries") or []:
            if _res(t).startswith("error"):
                return True
    return False


def clip_ok(arm, name):
    return any(c.get("clip") == name and _res(c).startswith("ok") for c in rec(arm).get("clips") or [])


def a_state(R):
    """ok stages, their seconds, the first raise, a table error, over the warm-up jobs (not the spare A3 job)."""
    ok, secs, err, tabs = set(), {}, None, None
    for arm in ("A", "A2", "A3"):
        if arm not in R or (arm == "A3" and "B2" in R and rec(arm).get("clips_asked")):
            continue
        st = stages(arm)
        for name, s in st.items():
            if _res(s) == "ok":
                ok.add(name)
                if isinstance(s.get("s"), (int, float)):
                    secs[name] = s["s"]
            elif _res(s).startswith("error") and err is None:
                err = f"stage {name} raised in job {arm}"
        fe = rec(arm).get("first_error")
        if fe and not any(_res(s).startswith("error") for s in st.values()) and tabs is None:
            tabs = f"job {arm}: {fe.get('what')} at rung {fe.get('rung')} in phase {fe.get('phase')}"
        if R[arm] == 6 and err is None and tabs is None:
            err = f"job {arm} failed (rc 6)"
    return ok, secs, err, tabs


def a_skip(ok):
    return ",".join(s for s in STAGES if s in ok and not (s == "audio" and "traces" not in ok)) or "-"


def plan():
    R = ran()
    ok, secs, err, tabs = a_state(R)
    complete = all(s in ok for s in STAGES)
    stuck = "A2" in R and "A3" not in R and not (ok_in("A2") - ok_in("A")) and bool(cut_in("A2"))
    spare = "A3" in R and bool(rec("A3").get("clips_asked"))
    a_closed = "A" in R and (complete or bool(err) or bool(tabs) or stuck or "A3" in R or "B2" in R)
    c_failed = "C" in R and (R["C"] == 6 or bool(rec("C").get("first_error")) or clip_failed("C"))
    c_closed = "C" in R and (not c_failed or "C68" in R)
    cases = sum([a_closed, "B2" in R, c_closed, "B1" in R, spare])
    est = ",".join(f"{k}={int(v) + 1}" for k, v in sorted(secs.items())) or "-"
    if "A" not in R:
        nxt = ("A", "-", "-", "-", "-")
    elif tabs and "B2" not in R:
        return cases, f"DONE the tables raised, {tabs}"
    elif not a_closed and "A2" not in R:
        nxt = ("A2", a_skip(ok), "-", "-", "-")
    elif not a_closed:
        nxt = ("A3", a_skip(ok), "-", "-", "-")
    elif "B2" not in R:
        nxt = ("B2", "audio,prompt,traces" if "vae" in secs else "all", "b2", est, "260")
    elif "C" not in R:
        nxt = ("C", "all", "b1,b2", "-", "150")
    elif c_failed and "C68" not in R:
        nxt = ("C68", "all", "b1,b2", "-", "150")
    elif "B1" not in R:
        nxt = ("B1", "all", "b1,b3", "-", "300")
    elif "A3" not in R and not clip_ok("B1", "b3"):
        nxt = ("A3", "all", "b3", "-", "60")
    else:
        return cases, "DONE every planned job ran"
    if len(R) >= MAXJOBS:
        return cases, f"DONE {len(R)} jobs used; not run: {nxt[0]} (clips {nxt[2]})"
    return cases, " ".join(nxt)


if __name__ == "__main__":
    cases, line = plan()
    print(cases if "--cases" in sys.argv[3:] else line)
