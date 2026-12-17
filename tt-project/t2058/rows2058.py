#!/usr/bin/env python3
"""Task 2058: one plain line of seconds for an arm (rows2058.py <arm> <frames>) or a case (rows2058.py --token <token> <arms>).

Reads the clip rows the driver wrote (out/<arm>/<arm>-<token>.json); timed clips only (no cold clip, no seed 41)."""
import json
import os
import statistics
import sys
from pathlib import Path

Q = Path(os.environ.get("T2058_Q", "/home/smarton/fasth3/data/t2058")) / "out"
NAME = {
    "hfs": "his Flash 6 fwd Sol (proxy; Console deployed identity unverified)",
    "hfd": "his Flash 6 fwd dense (proxy tree)",
    "hhs": "his HyperFlow 8 fwd Sol (proxy; Console deployed identity unverified)",
    "hhd": "his HyperFlow 8 fwd dense (proxy tree)",
    "ofd": "ours Flash 6 fwd as served (dense)",
    "ofc": "ours Flash 6 fwd with the proxy's Sol settings",
    "ohd": "ours HyperFlow 8 fwd as served (dense)",
    "ohc": "ours HyperFlow 8 fwd with the proxy's Sol settings",
    "ohk": "ours HyperFlow 8 fwd with the card's Sol set-up",
}
TRACKER = {("hhd", "text"): 20.1, ("hhd", "first+last"): 25.0, ("hhs", "text"): 14.0, ("hhs", "first+last"): 18.1,
           ("hfs", "text"): 12.1, ("hfs", "first+last"): 16.8}


for _n in "123":  # the same-submit pair (pairjob2058.sh): both arms in one broker job
    NAME["phs" + _n] = "his HyperFlow 8 fwd Sol (proxy; Console deployed identity unverified)"
    NAME["poc" + _n] = "ours HyperFlow 8 fwd with the proxy's Sol settings"
    TRACKER[("phs" + _n, "text")], TRACKER[("phs" + _n, "first+last")] = 14.0, 18.1


def rows(arm):
    out = []
    for f in sorted((Q / arm).glob(f"{arm}-*.json")):
        try:
            out.append(json.loads(f.read_text()))
        except Exception:
            pass
    return out


def main():
    if sys.argv[1] == "--token":
        token, arms, parts = sys.argv[2], sys.argv[3].split(","), []
        for arm in arms:
            f = Q / arm / f"{arm}-{token}.json"
            if f.exists():
                r = json.loads(f.read_text())
                parts.append(f"{NAME.get(arm, arm)} {r['call_s']:.2f} s ({r['forward_s']:.3f} s a forward)")
        print(f"{token}: " + " | ".join(parts) if parts else "")
        return
    arm, frames = sys.argv[1], int(sys.argv[2])
    parts = []
    for kind in ("text", "start picture", "first+last"):
        rs = [r for r in rows(arm) if r["frames"] == frames and r["kind"] == kind and r.get("timed")]
        if not rs:
            continue
        calls = [r["call_s"] for r in rs]
        fw = statistics.median(r["forward_s"] for r in rs)
        ref = TRACKER.get((arm, kind)) if frames == 243 else None
        parts.append(
            f"{kind} {statistics.median(calls):.2f} s a clip (seeds {', '.join(str(r['seed']) for r in rs)}: "
            f"{', '.join(f'{c:.2f}' for c in calls)}; {fw:.3f} s a forward"
            + (f"; his tracker {ref} s" if ref else "") + ")"
        )
    secs = {107: "4 s", 243: "10 s"}.get(frames, f"{frames} frames")
    print(f"{NAME.get(arm, arm)}, {secs} 1344x768 on blx04: " + "; ".join(parts) if parts else "")


if __name__ == "__main__":
    main()
