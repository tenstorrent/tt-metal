"""Task 1388: the head test job's records (label q7al, landing head) against job 263's and job 245's (label q7a).

pass: the plain 3-forward request's sigmas and latent equal h3c's, its frames equal h3co's (the 32 px decode by the
tree's table); served's 4-forward request equals job 245's in latent and frames; noise equal; no warnings; the commit
is the landing head. Prints one line per clip and HEADCHECK pass|fail; exit 0 on pass, 1 on fail, 2 a record missing.
"""

import json
import sys

R = "/home/smarton/fasth3/data/t1388/out/"
HEAD = sys.argv[1] if len(sys.argv) > 1 else "1f9728c085661fbdeda58b33bd0533edae5f308c"
LBL = sys.argv[2] if len(sys.argv) > 2 else "q7al"
ROWS = [
    ("h3t-s45", "h3c-s45", "h3co-s45", True),
    ("svr-s45", "svr-s45", "svr-s45", True),
    ("h3t-s46", "h3c-s46", "h3co-s46", False),
]


# The record carries no commit: the tree is the rootdir pytest printed, and that copy's COMMIT file.
W = f"/home/smarton/fasth3/data/t1388/tree-{HEAD[:12]}"
try:
    TREE = open(W + "/COMMIT").read().strip() == HEAD and any(
        line.startswith("rootdir: " + W) for line in open(R + LBL + "/run.last.log", errors="replace")
    )
except OSError:
    TREE = False


def rec(label, name):
    try:
        return json.load(open(f"{R}{label}/{label}-ex4fl-10-{name}.json"))
    except OSError:
        return None


bad = missing = 0
for new, lat, frm, required in ROWS:
    n, a, b = rec(LBL, new), rec("q7a", lat), rec("q7a", frm)
    if n is None:
        print(f"{new}: no record{'' if required else ' (optional clip)'}")
        missing += required
        continue
    checks = {
        "tree": TREE,
        "sigmas": n["video_sigmas"] == a["video_sigmas"] and n["audio_sigmas"] == a["audio_sigmas"],
        "noise": n["noise_sha256"] == a["noise_sha256"],
        "weights": n["weights"] == a["weights"],
        "latent": n["latent_sha256"] == a["latent_sha256"],
        "frames": n["crc32"] == b["crc32"],
        "no warnings": not n.get("warnings"),
    }
    bad += not all(checks.values())
    print(
        f"{new}: "
        + ", ".join(f"{k} {'equal' if v else 'DIFFER'}" for k, v in checks.items())
        + f" | sigmas {n['video_sigmas']} latent {n['latent_sha256']} crc {n['crc32']} (want {a['latent_sha256']} {b['crc32']})"
        + f" render_s {n.get('render_s')} warnings {n.get('warnings')}"
    )
print("HEADCHECK", "fail" if bad else ("missing" if missing else "pass"))
sys.exit(1 if bad else (2 if missing else 0))
