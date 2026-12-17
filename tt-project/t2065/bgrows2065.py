#!/usr/bin/env python3
"""task 2065: the background-stability rows of one phase (bgstab.py, luma plane of the raw frames), one line per arm
and seed against task 2058's dense clip. usage: bgrows2065.py <st|se>"""
import json
import sys

Q = "/home/smarton/fasth3/data/t2065/out"


def main():
    print("background (bgstab, reading yplane; the ratio counts camera and subject motion: no arm ends on it alone)")
    for l in open(f"{Q}/bg-{sys.argv[1]}.jsonl"):
        r = json.loads(l)
        a, d = r["arm"], r["dense"]
        print(
            f"{r['label']}: swim {a['swim_mean']:.3f} px (dense {d['swim_mean']:.3f}), ratio {r['ratio_mean']} on dense's mask, "
            f"{r.get('ratio_own')} on its own mask, static share {a['static_frac']:.3f} (dense {d['static_frac']:.3f}), "
            f"masks overlap {a.get('mask_iou')}, camera {a['cam_px']:.3f} px a frame (dense {d['cam_px']:.3f})"
        )


if __name__ == "__main__":
    main()
