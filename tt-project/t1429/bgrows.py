#!/usr/bin/env python3
"""bgrows.py <bg-*.jsonl>...: the background-stability rows of t990/bgstab.py, arm against served (S) from the same
noise. A pair counts when both cameras move 0.5 px a frame or more and within 3x of each other; judge by ratio_own
(outside from about 1.3-1.5), and by the arm keeping 0.7 or more of S's static share."""
import json
import sys

for path in sys.argv[1:]:
    print(f"== {path}")
    print(f"{'pair':22} {'counts':>6} {'cam S':>6} {'cam arm':>7} {'swim S':>7} {'swim arm':>8} {'ratio_own':>9} {'ratio_mean':>10} {'static S':>8} {'arm':>6} {'iou':>5}")
    for r in (json.loads(x) for x in open(path) if x.strip()):
        if not r.get("valid"):
            print(f"{r['label']:22} invalid: {r.get('why', '')}")
            continue
        d, a = r["dense"], r["arm"]
        own = a.get("own", {})
        cd, ca = d.get("cam_px", 0), own.get("cam_px", a.get("cam_px", 0))
        counts = min(cd, ca) >= 0.5 and max(cd, ca) <= 3 * max(min(cd, ca), 1e-6)
        print(f"{r['label']:22} {'yes' if counts else 'no':>6} {cd:6.2f} {ca:7.2f} {d['swim_mean']:7.3f} {own.get('swim_mean', a['swim_mean']):8.3f} "
              f"{r.get('ratio_own', float('nan')):9.3f} {r.get('ratio_mean', float('nan')):10.3f} {d['static_frac']:8.3f} {a['static_frac']:6.3f} {a.get('mask_iou', 0):5.2f}")
