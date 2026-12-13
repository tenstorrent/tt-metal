"""same1777.py: FastH3 task 1777. Are this job's as-served and 3 small + 2 full clips the same clips as task 1771's?
Compares latent_sha256, frames_sha256 and the video noise hash per clip name between
/home/smarton/fasth3/data/stream-2p2/out/em-b1777/results.jsonl and task 1771's results.jsonl. Also says that each
2 small + 2 full clip started from the same noise as the as-served and the 3 small + 2 full clip of its seed. Exit 0 all equal, 1 not.
Usage: python3 same1777.py [this results.jsonl] [task 1771's results.jsonl]"""
import json
import sys

A = sys.argv[1] if len(sys.argv) > 1 else "/home/smarton/fasth3/data/stream-2p2/out/em-b1777/results.jsonl"
B = sys.argv[2] if len(sys.argv) > 2 else "/home/smarton/fasth3/data/stream-3p2/out/em-b1771/results.jsonl"


def rows(p):
    out = {}
    for line in open(p):
        r = json.loads(line)
        out[r["clip"]] = r  # the last row of a clip wins (a clip rendered again after a stop)
    return out


def noise(r):
    n = r.get("noise_sha256")
    return json.dumps(n, sort_keys=True) if n is not None else None


a, b = rows(A), rows(B)
bad = 0
for mode in ("em-ex4fl-10-f4-eu", "em-ex4fl-10-f3r2-2p"):
    for s in (44, 42, 43):
        c = "%s-s%d" % (mode, s)
        if c not in a or c not in b:
            print("%s: missing (here %s, task 1771 %s)" % (c, c in a, c in b)); bad = 1; continue  # fmt: skip
        eq = {k: a[c].get(k) == b[c].get(k) and a[c].get(k) is not None for k in ("latent_sha256", "frames_sha256")}
        eq["noise"] = noise(a[c]) == noise(b[c]) and noise(a[c]) is not None
        print("%s: latent %s, frames %s, noise %s (frames %s)" % (
            c, *("equal" if eq[k] else "DIFFERS" for k in ("latent_sha256", "frames_sha256", "noise")), str(a[c].get("frames_sha256"))[:12]))  # fmt: skip
        bad |= 0 if all(eq.values()) else 1
for s in (44, 42, 43):
    c, d = "em-ex4fl-10-f2r2-2p-s%d" % s, "em-ex4fl-10-f4-eu-s%d" % s
    if c not in a or d not in a:
        print("%s: missing" % c); bad = 1; continue  # fmt: skip
    # a two-pass clip records two draws (the first is the one-pass clip's own draw, the second the full pass's)
    e = "em-ex4fl-10-f3r2-2p-s%d" % s
    n, n1, n32 = a[c].get("noise_sha256"), a[d].get("noise_sha256"), (a.get(e) or {}).get("noise_sha256")
    first = bool(n) and bool(n1) and n[0] == n1[0]
    same = bool(n) and n == n32
    print("%s: first draw %s the as-served clip's, both draws %s the 3 small + 2 full clip's" % (
        c, "equals" if first else "DIFFERS from", "equal" if same else "DIFFER from"))
    bad |= 0 if first and same else 1
print("SAME_END rc=%d" % bad)
sys.exit(bad)
