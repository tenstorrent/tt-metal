#!/usr/bin/env python3
"""wake1418.py: the record and one-frame-cut rows of task 1418's wake (reads only; run with -I).
Records: per clip the arm, forwards, start noise sha256 (equal to the served arm's of the same seed, kind and
length?), prompt sha256, warnings and render seconds. Cut rows (line C1 of RULE-1418-ADDENDUM-PROMPTARMS.txt and
near copies, P5): the largest whole-frame |frame - previous| with its frame, the median and the near-copy share,
Chili's and the served export's clips (base rows) beside ours."""
import glob, json, os

D = "/home/smarton/fasth3/data/t1418/out"
R = "/home/smarton/fasth3/private/mystic-chili/rows"
recs = {}
for p in sorted(glob.glob(D + "/*/*.json")):
    try:
        j = json.load(open(p))
    except Exception as e:
        print("unreadable record", p, e)
        continue
    if "token" in j:
        recs[j["name"]] = j


def nz(j):
    n = j.get("noise_sha256") or [{}]
    n = n[0] if isinstance(n, list) else n
    return str(n.get("video", ""))[:12] if isinstance(n, dict) else str(n)[:12]


ref = {}
for n, j in recs.items():
    if j.get("arm") in ("S", "Sk") and j.get("case") in ("ex4", "ex4fl") and n.startswith("mys-"):
        ref[(j["seed"], j["seconds"], j.get("kind"))] = nz(j)
print("== records (noise= against the served arm of label mys, same seed and length; the first draw's video tensor)")
print(f"{'clip':30s} {'arm':4s} fw low+ref noise        same prompt       warn render_s")
for n, j in sorted(recs.items()):
    r = ref.get((j["seed"], j["seconds"], j.get("kind")))
    same = "-" if r is None else ("yes" if r == nz(j) else "NO")
    print(f"{n:30s} {str(j.get('arm')):4s} {j.get('ran_forwards')!s:>2s} {j.get('lowres_forwards')!s:>2s}+{j.get('refine_forwards')!s:<2s}"
          f" {nz(j):12s} {same:4s} {str(j.get('prompt_sha256')):12s} {len(j.get('warnings') or []):4d} {j.get('render_s')}")
    for w in (j.get("warnings") or [])[:3]:
        print("    warning:", str(w)[:160])

print("== one-frame cut (C1: largest whole-frame change under 10) and near copies (P5: under 1%)")
print(f"{'clip':30s} {'max_d':>6s} frame {'median':>6s} near%  C1")
for f in ("base", "basefl", "arms"):
    p = os.path.join(R, f, "nearcopy.jsonl")
    if not os.path.exists(p):
        continue
    seen = {}
    for line in open(p):
        try:
            l = json.loads(line)
        except Exception:
            continue
        seen[l.get("name") or os.path.basename(l["path"]).rsplit(".", 1)[0]] = l
    for n, l in sorted(seen.items()):
        w = l["whole"]
        d = w["d"]
        m = max(d)
        print(f"{n:30s} {m:6.1f} {d.index(m) + 1:5d} {w['median']:6.2f} {100 * w['near_share']:5.1f}  {'holds' if m < 10 else 'MISS'}")
