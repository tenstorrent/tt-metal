"""control1418.py: task 1418's control table (RULE-1418-ADDENDUM-CONTROL.txt): arm S as served on ex1 (FreshMart owl,
the text agrees with the picture, static shot) and ex6 (woman and yak, orbit), seeds 44, 42, 43, with the hedgehog
rows of arm S and of arm NT (the text without the plant clause, with the stay clause) beside. Reads rows only."""
import glob
import json
import os
import time

D = "/home/smarton/fasth3/data/t1418/out/mys"
R = "/home/smarton/fasth3/private/mystic-chili/rows"
os.environ["TZ"] = "America/Los_Angeles"
time.tzset()


def nz(j):
    n = j.get("noise_sha256") or [{}]
    n = n[0] if isinstance(n, list) else n
    return str(n.get("video", ""))[:12] if isinstance(n, dict) else str(n)[:12]


def rec(n):
    try:
        return json.load(open(f"{D}/{n}.json"))
    except Exception:
        return {}


def near(folder):
    seen = {}
    p = f"{R}/{folder}/nearcopy.jsonl"
    if os.path.exists(p):
        for line in open(p):
            try:
                l = json.loads(line)
            except Exception:
                continue
            seen[l.get("name") or os.path.basename(l["path"]).rsplit(".", 1)[0]] = l["whole"]
    return seen


def js(p):
    try:
        return json.load(open(p))
    except Exception:
        return {}


NC = {"control": near("control"), "arms": near("arms")}
print(f"CONTROL.txt written {time.strftime('%H:%M PST %m-%d')} by tt-project/t1418/control1418.py")
print("Arm S = Mystic as served (fused file v1tm025, one pass, 8 Euler forwards, shift 12, text alone at 1344x768,")
print("start-picture job), tree ltx-rt f0920c13c067, blx04. Rows on the raw export (x264 veryfast crf 17, no filter) of our")
print("lossless frames; C1 (largest whole-frame change, holds under 10) and near% on the lossless frames themselves.")
print("kept_*: bgkept.py, the top 45% band of frame 0 found again at 25/50/75/100% of the clip. noise 'same' = the start")
print("noise sha256 equals arm S's on the hedgehog at that seed.")
print()
h = f"{'clip':24s} {'k25':>5s} {'k50':>5s} {'k75':>5s} {'k100':>5s} {'kmin':>5s} {'max_d':>6s} {'frame':>5s} {'med':>5s} {'near%':>5s} {'C1':5s} {'cam':>5s} {'net':>5s} {'zoom':>5s} {'held':>5s} {'noise':5s} {'prompt':12s} warn render_s"
for title, folder, cases in (("control scenes, arm S", "control", ("ex1", "ex6")), ("the hedgehog, arm S and arm NT (beside)", "arms", ("ex4", "ex4ncst"))):
    print(f"== {title} ==")
    print(h)
    for case in cases:
        for s in (44, 42, 43):
            n = f"mys-{case}-10-S-s{s}"
            j = rec(n)
            if not j:
                print(f"{n:24s} not rendered")
                continue
            b = js(f"{R}/{folder}/{n}.bg.json")
            sw = js(f"{R}/control/{n}.swim.json") or js(f"{R}/swim/{n}.json")
            w = NC[folder].get(n) or {}
            d = w.get("d") or [float("nan")]
            m = max(d)
            cad = ""
            try:
                t = open(f"{R}/{folder}/{n}.cadence.txt").read().split("|")[0].split()
                cad = t[t.index("held") + 1]
            except Exception:
                pass
            same = "same" if nz(j) == nz(rec(f"mys-ex4-10-S-s{s}")) else "NO"
            print(f"{n:24s} {b.get('kept_25', ''):>5} {b.get('kept_50', ''):>5} {b.get('kept_75', ''):>5} {b.get('kept_100', ''):>5} {b.get('kept_min', ''):>5}"
                  f" {m:6.1f} {d.index(m) + 1 if m == m else 0:5d} {w.get('median', float('nan')):5.2f} {100 * w.get('near_share', float('nan')):5.1f} {'holds' if m < 10 else 'MISS':5s}"
                  f" {sw.get('cam_px_s', ''):>5} {sw.get('cam_net_px', ''):>5} {sw.get('zoom_pct_s', ''):>5} {cad:>5s} {same:5s} {str(j.get('prompt_sha256'))[:12]:12s}"
                  f" {len(j.get('warnings') or []):4d} {j.get('render_s')}")
            for x in (j.get("warnings") or [])[:3]:
                print("    warning:", str(x)[:160])
    print()
print("== crisp.py version 2 on ex1 (windows sign 500,95,440,130 and owl 590,530,85,65; 1.00 = the start picture) ==")
for f in sorted(glob.glob(f"{R}/control/*.crisp.txt")):
    print(open(f).read().rstrip())
