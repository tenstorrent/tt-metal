"""Task 1770: seconds a clip of a port arm from its own job record (results.jsonl of out/<label>).
Per clip: whole call, per forward (mean of the step gaps), before the first forward, after the last, host load.
usage: secs1770.py <label> [<label> ...]"""
import json, sys

D = "/home/smarton/fasth3/data/t1740/swap/out"
for label in sys.argv[1:]:
    try:
        rows = [json.loads(l) for l in open(f"{D}/{label}/results.jsonl")]
    except OSError as e:
        print(f"SECS {label} unread: {e}")
        continue
    for i, r in enumerate(rows):
        t = r.get("step_t") or []
        if len(t) < 2 or "call_s" not in r:
            print(f"SECS {label} {r.get('clip')} unread")
            continue
        fwd = (t[-1] - t[0]) / (len(t) - 1)
        pre, post = t[0] - fwd, r["call_s"] - t[-1]
        host = {k: v for k, v in r.items() if "load" in k.lower() and not isinstance(v, dict)}
        for k, v in r.items():
            if isinstance(v, dict):
                host.update({f"{k}.{a}": b for a, b in v.items() if "load" in a.lower() and "upload" not in a.lower()})
        dp = r.get("decode_profile", {})
        print(
            f"SECS {label} clip {i + 1} ({'cold' if i == 0 else 'steady'}) seed {str(r.get('clip'))[-2:]}: whole {r['call_s']:.2f} s"
            f" = {len(t)} x {fwd:.3f} + before {pre:.2f} + after {post:.2f} (residue {r['call_s'] - len(t) * fwd - pre - post:+.2f});"
            f" decode device {dp.get('device', float('nan')):.2f} s; host {host}"
        )
