# times1808.py <results dir>: the time split of each timed clip, from the run logs the sender pulled
# (<dir>/out/<set>/run-*.log). The pipeline's own lines are used: 'reference encode', 'denoise breakdown: preamble |
# first step | steady over 5 steps', 'VAE decode profile'; a clip's wall seconds are the driver's (T1808 ROW).
# Prints one JSON line per clip and a mean line per arm: forwards = first step + steady, rest = wall minus the named parts.
import glob
import json
import re
import sys
from collections import defaultdict

D = sys.argv[1]
PAT = {
    "ref_prepare": re.compile(r"reference prepare (\d+\.\d+) s"),
    "ref_encode": re.compile(r"reference encode (\d+\.\d+) s"),
    "vae": re.compile(r"VAE decode profile: (\d+\.\d+) s"),
    "audio": re.compile(r"[Aa]udio decode[^0-9]*(\d+\.\d+) ?s"),
    "encode": re.compile(r"(?:keyframe|anchor|image|picture) encode[^0-9]*(\d+\.\d+) ?s"),
    "text": re.compile(r"(?:text|prompt) encod\w*[^0-9]*(\d+\.\d+) ?s"),
}
BRK = re.compile(r"denoise breakdown: preamble (\d+\.\d+)s.*?first step (\d+\.\d+)s \| steady (\d+\.\d+)s over (\d+) steps \((\d+) ms/step\)")
rows = []
for log in sorted(glob.glob(f"{D}/out/*/run-*.log")):
    cur = defaultdict(float)
    for line in open(log, errors="replace"):
        m = BRK.search(line)
        if m:
            cur.update(preamble=float(m[1]), first=float(m[2]), steady=float(m[3]), steady_n=int(m[4]), ms_step=int(m[5]))
            continue
        for k, p in PAT.items():
            m = p.search(line)
            if m:
                cur[k] += float(m[1])
        i = line.find("T1808 ROW ")
        if i >= 0:
            try:
                r = json.loads(line[i + 10:])
            except ValueError:
                cur = defaultdict(float)
                continue
            if r.get("kind") in ("clip", "warm") and "wall_s" in r:
                c = dict(cur)
                named = sum(c.get(k, 0.0) for k in ("ref_prepare", "ref_encode", "preamble", "first", "steady", "vae", "audio", "encode", "text"))
                rows.append({"arm": r["arm"], "seed": r["seed"], "kind": r["kind"], "wall": r["wall_s"], "seq": r.get("seq"), **c,
                             "forwards": round(c.get("first", 0) + c.get("steady", 0), 2), "rest": round(r["wall_s"] - named, 2)})
            cur = defaultdict(float)
for r in rows:
    if r["kind"] == "clip":
        print(json.dumps(r))
arms = defaultdict(list)
for r in rows:
    if r["kind"] == "clip":
        arms[r["arm"]].append(r)
for a, rs in arms.items():
    keys = ("wall", "ref_encode", "preamble", "first", "steady", "ms_step", "forwards", "vae", "audio", "encode", "text", "rest")
    print("MEAN", a, len(rs), json.dumps({k: round(sum(r.get(k, 0.0) for r in rs) / len(rs), 2) for k in keys}), "seq", rs[0]["seq"])
