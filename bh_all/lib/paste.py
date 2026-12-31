# paste.py <OUT> <paste.md> [key ...]: one Markdown file with what a run_all.sh OUT folder holds, to paste back.
# Reads OUT only; needs nothing but python3. Keys default to every PR folder in OUT that has a status.txt.
#
# The file shows SUMMARY.md as it is, then one JSON block: per PR its meta.txt, status.txt, the tt-llk rows (llk.json),
# every ttnn run's per-config medians and kspan stats, the bit-exact verdict with any differing set, run.log, and the
# end of the log of each failed stage. The last line, canonical-sha256, is the sha256 of the JSON data serialized with
# sorted keys and no spaces; the JSON also holds the sha256 of SUMMARY.md. A paste that lost or changed anything fails
# the check (check_bw.py on the receiving side), while reindented JSON or trailing spaces do not.
import datetime
import glob
import hashlib
import json
import os
import platform
import re
import sys

out, dest = sys.argv[1], sys.argv[2]
keys = sys.argv[3:] or sorted(os.path.basename(os.path.dirname(f)) for f in glob.glob(f"{out}/*/status.txt"))
TAIL = 40


def kv(path):
    d = {}
    if os.path.exists(path):
        for line in open(path).read().splitlines():
            if "=" in line:
                k, v = line.split("=", 1)
                d[k] = v
    return d


def text(path):
    return open(path, errors="replace").read() if os.path.exists(path) else None


def tail(path, n=TAIL):
    t = text(path)
    return None if t is None else t.splitlines()[-n:]


def rnd(x, nd):
    if isinstance(x, float):
        return round(x, nd)
    if isinstance(x, list):
        return [rnd(v, nd) for v in x]
    if isinstance(x, dict):
        return {k: rnd(v, nd) for k, v in x.items()}
    return x


def norm(t):
    """SUMMARY.md as compared on both sides: lines without trailing spaces, no blank lines at the ends."""
    return "\n".join(line.rstrip() for line in t.strip("\n").splitlines())


def ttnn_runs(d, g):
    """Every run of group g: {"configs": [...], "runs": {name: [median per config]}, "kspan": {name: stats}}."""
    runs, configs, kstats = {}, [], {}
    for f in sorted(glob.glob(f"{d}/ttnn/{g}_*_[0-9].json")):
        name = os.path.basename(f)[:-5]
        data = json.load(open(f))
        runs[name] = data
        configs += [k for k, v in data.items() if isinstance(v, dict) and k not in configs]
        ks = f"{d}/ttnn/{name}.kspan.json"
        if os.path.exists(ks):
            kstats[name] = rnd(json.load(open(ks)), 3)
    med = {n: [round(r[k]["median"], 1) if isinstance(r.get(k), dict) and "median" in r[k] else None for k in configs]
           for n, r in runs.items()}
    rejected = {n: {k: v["rejected"] for k, v in r.items() if isinstance(v, dict) and "rejected" in v} for n, r in runs.items()}
    return {"configs": configs, "runs": med, "kspan": kstats, "rejected": {n: v for n, v in rejected.items() if v}}


def bits(d):
    lines = (text(f"{d}/bits.txt") or "").splitlines()
    differing = [l for l in lines if re.search(r"differing=(?!0\b)|missing|MISMATCH", l)]
    words = [l for l in lines if l.startswith("words=")]
    return {"status": (text(f"{d}/bits.status") or "").strip() or None,
            "sets": sum(1 for l in lines if "differing=" in l), "words_line": words[-1] if words else None,
            "differing_or_missing": differing, "last_line": lines[-1] if lines else None}


def failed_logs(d, status):
    """The end of the log behind each stage that is not ok."""
    logs = {}
    for stage, st in status.items():
        if st in ("ok", "skipped", "BIT-EXACT"):
            continue
        if stage == "llk":
            paths = [f"{d}/logs/llk.log"]
        elif stage.startswith("ttnn_"):
            m = re.search(r"(main|branch) run (\d+)", st)
            g = stage[5:]
            paths = [f"{d}/ttnn/{g}_{m.group(1)}_{m.group(2)}.log"] if m else sorted(glob.glob(f"{d}/ttnn/{g}_*.log"))[-1:]
        elif stage == "bits":
            paths = sorted(glob.glob(f"{d}/bits/*.log")) + [f"{d}/bits.txt"]
        else:
            paths = [f"{d}/logs/git.log"]
        for p in paths:
            t = tail(p)
            if t is not None:
                logs[os.path.relpath(p, out)] = t
    return logs


summary = text(f"{out}/SUMMARY.md") or ""
data = {"version": 1, "generated_utc": datetime.datetime.utcnow().strftime("%Y-%m-%d %H:%M"), "host": platform.node(),
        "out": out, "keys": keys, "summary_sha256": hashlib.sha256(norm(summary).encode()).hexdigest(),
        "run_log": (text(f"{out}/run.log") or "").splitlines(), "prs": {}}
for k in keys:
    d = f"{out}/{k}"
    meta, status = kv(f"{d}/meta.txt"), kv(f"{d}/status.txt")
    llk = json.loads(text(f"{d}/llk.json")) if os.path.exists(f"{d}/llk.json") else None
    groups = [g for g in meta.get("groups", "").split(",") if g]
    data["prs"][k] = {
        "meta": meta, "status": status,
        "llk": rnd(llk, 3) if llk else None,
        "ttnn": {g: {"compare": rnd(json.loads(text(f"{d}/ttnn_{g}.json")), 3) if os.path.exists(f"{d}/ttnn_{g}.json") else None,
                     **ttnn_runs(d, g)} for g in groups},
        "bits": bits(d),
        "failed_logs": failed_logs(d, status),
    }

canon = json.dumps(data, sort_keys=True, separators=(",", ":"))
digest = hashlib.sha256(canon.encode()).hexdigest()
body = json.dumps(data, indent=1)
# one line per number list
body = re.sub(r"\[\s*((?:-?[\d.]+|null)(?:,\s*(?:-?[\d.]+|null))*)\s*\]",
              lambda m: "[" + ",".join(x.strip() for x in m.group(1).split(",")) + "]", body)
with open(dest, "w") as f:
    f.write(f"# Perf bundle results: {' '.join(keys)}\n\n")
    f.write(f"From `{out}` on {platform.node()}, written {data['generated_utc']} UTC. Paste the whole file back "
            "unchanged; the last line lets the receiver check it.\n\n")
    f.write("## SUMMARY.md\n\n<!-- summary-start -->\n" + norm(summary) + "\n<!-- summary-end -->\n\n")
    f.write("## Data\n\n```json\n" + body + "\n```\n\n")
    f.write(f"canonical-sha256: {digest}\n")
print(f"wrote {dest}: {os.path.getsize(dest)} bytes, keys {' '.join(keys)}, canonical-sha256 {digest}")
for k in keys:
    p = data["prs"][k]
    print(f"  {k}: " + " ".join(f"{s}={v}" for s, v in p["status"].items()))
