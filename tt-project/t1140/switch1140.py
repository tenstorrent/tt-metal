#!/usr/bin/env python3
"""switch1140.py: the switches a clip's job really applied, copied from the job's own records (task #1140).

  switch1140.py <clip name>...          one line per clip: at load, on the request, as built, and the job log's own line
  switch1140.py --short <clip name>     the few words a title or a notify uses
  switch1140.py --line <clip name>      the full line alone
  switch1140.py --all                   every clip of clips/index.jsonl (the page writes this to SWITCHES.txt)
Read for each clip: its row in clips/index.jsonl (job, label, arm_env: what the request set), the load record of that job
in the label's setup.jsonl (`switches`: the environment the pipeline was built in; a newer clip record carries it itself
as load_switches), the clip record's built attention matmul fidelity, and the `load_switches=` line run1140.sh printed
into the broker's job log. No leg's switches are typed here: a job that set none prints "none set".
Run with `python -I`.
"""
import glob
import json
import re
import sys
from pathlib import Path

OUT = Path("/home/smarton/fasth3/private/sulphur3")
RUN = Path("/home/smarton/fasth3/data/t1140/out")
LOGS = "/var/log/tt-device-broker"
# The four speed defaults a ComfyUI-layout (pruned) file gets on our tree, and the switch that turns each off at load:
# balanced AGMM, and LoFi on the to_qkv, feed-forward-up and ring-attention matmuls.
FOUR = ("MINIMAX_H3_AGMM_MODE", "MINIMAX_H3_QKV_MM_FIDELITY", "MINIMAX_H3_FF_UP_MM_FIDELITY", "MINIMAX_H3_SDPA_MM_FIDELITY")


def model_switches(env):
    """A recorded environment without the driver's own T1140_ keys and without file paths."""
    return {k: v for k, v in sorted((env or {}).items()) if not k.startswith("T1140_") and not str(v).startswith("/")}


def load_record(label, job):
    """The load record of the job in the label's setup.jsonl (its last one), or None."""
    f, got = RUN / label / "setup.jsonl", None
    for line in f.read_text().splitlines() if f.exists() else []:
        try:
            x = json.loads(line)
        except ValueError:
            continue
        if x.get("kind") == "load" and str(x.get("job")) == str(job):
            got = x
    return got


def job_log_line(job):
    """The load_switches= line of the job's broker log as a dict, the log's path; (None, path or None) when there is none."""
    logs = sorted(glob.glob(f"{LOGS}/*_{job}.log"))
    if not logs:
        return None, None
    try:
        text = Path(logs[-1]).read_text(errors="replace")
    except OSError:
        return None, logs[-1]
    m = re.search(r"\] load_switches=(.*)", text)
    if not m:
        return None, logs[-1]
    return dict(x.split("=", 1) for x in m.group(1).split() if "=" in x), logs[-1]


def read(r):
    """What the records of a clip's job say: load switches (None: no record), request switches, as built, sources."""
    label, job, src = r.get("label"), r.get("job"), "the clip record"
    load = r.get("load_switches")
    if load is None:
        x = load_record(label, job)
        load, src = (x.get("switches"), str(RUN / label / "setup.jsonl")) if x else (None, None)
    built = r.get("sdpa_matmul_fidelity_built")
    own = RUN / str(label) / f"{r.get('name')}.json"
    if built is None and own.exists():
        built = json.loads(own.read_text()).get("sdpa_matmul_fidelity_built")
    return {"load": None if load is None else model_switches(load), "request": model_switches(r.get("arm_env")),
            "built": built, "source": src, "job": job, "label": label}


def four(load):
    """The state of the four speed defaults, from the load switches of the job."""
    if load is None:
        return "switches not in the job record"
    got = {k: load.get(k) for k in FOUR}
    if not any(got.values()):
        pruned = load.get("H3_TRANSFORMER_LAYOUT") == "comfy_pruned"
        return "none of the four speed-default switches set" + (" (ComfyUI layout: the four are on)" if pruned else "")
    off = str(got[FOUR[0]]).lower() == "accurate" and all(str(got[k]).lower().startswith("hifi") for k in FOUR[1:])
    values = ", ".join(dict.fromkeys(str(got[k]) for k in FOUR))
    return f"the four speed defaults off ({values})" if off else "the four speed defaults partly set: " + " ".join(f"{k}={v}" for k, v in got.items())


def short(r):
    s = read(r)
    if r.get("mode") == "e" and s["load"] is not None and not any(s["load"].get(k) for k in FOUR):
        return "tt-metal main at its own defaults (no switch set)"
    tree = "tt-metal main" if r.get("mode") == "e" else "our tree"
    return f"{tree}, {four(s['load'])}"


def line(r):
    s = read(r)
    kv = lambda d: " ".join(f"{k}={v}" for k, v in d.items()) or "none set"  # noqa: E731
    out = f"switches copied from job {s['job']}'s records: at load " + ("no load record" if s["load"] is None else kv(s["load"]))
    out += f"; on the request {kv(s['request'])}; attention matmul fidelity as built {s['built']}"
    logged, path = job_log_line(s["job"])
    if logged is None:
        out += "; no load_switches line in the job log" + (f" {path}" if path else "")
    elif s["load"] is not None:
        differ = {k: (v, s["load"].get(k)) for k, v in logged.items() if s["load"].get(k) != v}
        out += f"; the load_switches line of {path} " + ("agrees" if not differ else f"differs: {differ}")
        if not logged:
            out += " (it is empty)"
    return out + (f" [load record: {s['source']}]" if s["source"] else "")


def rows():
    seen = {}
    for text in open(OUT / "clips" / "index.jsonl"):
        r = json.loads(text)
        seen[r["name"]] = r
    return seen


if __name__ == "__main__":
    args, seen = sys.argv[1:], rows()
    if args[:1] == ["--short"]:
        print(short(seen[args[1]]))
    elif args[:1] == ["--line"]:
        print(line(seen[args[1]]))
    else:
        for name in (seen if args[:1] == ["--all"] else args):
            print(f"{name}: {short(seen[name])}. {line(seen[name])}")
