#!/usr/bin/env python3
"""t1081: the speed lines of one job folder, for the chain's note (no quality here).

  python3 -I note1081.py <job out folder>

Decode seconds per clip of every decode block (timed decodes only; the two untimed ones of a block are left out):
mean (min-max), with the device part and the joining of the chunks apart; how many of the default decodes gave the
frames of the served decode; and the render seconds of the clips the job rendered.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path


def rows(p):
    return [json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []


def span(v, nd=2):
    return f"{sum(v) / len(v):.{nd}f} ({min(v):.{nd}f}-{max(v):.{nd}f})" if v else "none"


def main(out):
    out = Path(out)
    parts = []
    dec = defaultdict(list)
    for r in rows(out / "decodes.jsonl"):
        if not r.get("warm_up"):
            dec[r["stem"]].append(r)
    last = {}
    for r in rows(out / "results.jsonl"):
        last[r["name"]] = r
    for stem, rs in dec.items():
        rs = list({r["name"]: r for r in rs}.values())
        p = [r.get("decode_profile") or {} for r in rs]
        same = [last[r["name"]].get("same_as_served_decode") for r in rs if r["name"] in last]
        s = f"{stem}: decode {span([r['decode_wall_s'] for r in rs])} s over {len(rs)} clips"
        dev, join = [x["device"] for x in p if "device" in x], [x["readback_join"] for x in p if "readback_join" in x]
        if dev:
            s += f", device {span(dev)}"
        if join:
            s += f", joining {span(join)}"
        if any(x is not None for x in same):
            s += f", {sum(1 for x in same if x)} of {sum(1 for x in same if x is not None)} equal to the served decode"
        parts.append(s)
    ren = defaultdict(list)
    for r in rows(out / "renders.jsonl") + [r for r in last.values() if "render_s" in r]:
        if not r.get("warm_up") and "error" not in r:
            ren[r["name"].rsplit("-c", 1)[0]].append(r)
    for stem, rs in ren.items():
        rs = list({r["name"]: r for r in rs}.values())
        parts.append(f"{stem}: clip {span([r['render_s'] for r in rs])} s over {len(rs)} clips ({rs[0]['forwards']} forwards, {rs[0]['attention']})")
    errs = [r["name"] for r in rows(out / "renders.jsonl") + list(last.values()) if "error" in r]
    if errs:
        parts.append(f"errors: {', '.join(errs[:4])}")
    print("; ".join(parts) if parts else "no timed rows yet")


if __name__ == "__main__":
    main(sys.argv[1])
