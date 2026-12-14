#!/usr/bin/env python3
# t1843: short table of a cmpblk1843.py output file: a line a point with PCC / relative error of each stream.
#   rows1843.py cmp.txt [cmp-yardstick.txt]   (with a second file: its relative errors beside, and the ratio)
import json
import sys


def read(p):
    rows, other = {}, []
    for line in open(p):
        if line.startswith("CMPBLK {"):
            r = json.loads(line[7:])
            rows[r.get("point", "?")] = r
        elif line.startswith("CMPBLK"):
            other.append(line.strip()[:300])
    return rows, other


def main():
    rows, other = read(sys.argv[1])
    yard = read(sys.argv[2])[0] if len(sys.argv) > 2 else {}
    for o in other:
        if not o.startswith("CMPBLK_LAYOUT"):
            print(o)
    for point, r in rows.items():
        parts = []
        for k in ("text", "audio", "video"):
            v = r.get(k)
            if isinstance(v, dict) and "pcc" in v:
                s = f"{k[0]} {v['pcc']:.5f} {100 * v['rel_l2']:.2f}%"
                y = (yard.get(point) or {}).get(k)
                if isinstance(y, dict) and y.get("rel_l2"):
                    s += f" (yard {100 * y['rel_l2']:.2f}% x{v['rel_l2'] / y['rel_l2']:.1f})"
                parts.append(s)
        print(f"{point:<24} " + " | ".join(parts))


if __name__ == "__main__":
    main()
