#!/usr/bin/env python3
"""decode1612.py <folder with drive1612.py's clip records (*.json)>: ONE line on the VAE decode of the text clips,
arm s (as served) against arm d (H3_VAE_DECODER_MM_FIDELITY=off). Rows: text alone, no warm-up clip, and at least two
decodes made by the clip's process before its own (decode_n >= 2). Per arm: the number of clips, then mean (min-max)
seconds of the decode call (decode_s; the vae marks when a record has none), of its device part and of the joining
(decode_device_s, decode_blend_s: the VAE's own profile lines), and the mean 1-minute load of the host; last the
difference of the means, d minus s. Prints `no rows` when either arm has no row. Reads only; no device."""
import glob
import json
import os
import sys


def rows(folder):
    out = {"s": [], "d": []}
    for path in sorted(glob.glob(os.path.join(folder, "*.json"))):
        try:
            r = json.load(open(path))
        except (OSError, ValueError):
            continue
        if not isinstance(r, dict) or "clip" not in r or r.get("arm") not in out:
            continue  # times.json, or a clip of another arm
        n = r.get("decode_n")
        if r.get("mode") != "text alone" or r.get("warm_up_clip") or not isinstance(n, int) or n < 2:
            continue
        marks = r.get("marks") or {}
        decode = r.get("decode_s")
        if decode is None and "vae:start" in marks and "vae:end" in marks:
            decode = marks["vae:end"] - marks["vae:start"]
        out[r["arm"]].append(
            {"decode": decode, "device": r.get("decode_device_s"), "blend": r.get("decode_blend_s"), "load1": (r.get("host") or {}).get("load1")}
        )
    return out


def mean(rs, key):
    xs = [float(r[key]) for r in rs if r[key] is not None]
    return (sum(xs) / len(xs), min(xs), max(xs)) if xs else None


def main():
    if len(sys.argv) != 2 or not os.path.isdir(sys.argv[1]):
        print("no rows")
        return
    got = rows(sys.argv[1])
    if not got["s"] or not got["d"]:
        print("no rows")
        return
    parts, means = [], {}
    for arm, what in (("s", "served"), ("d", "fidelity off")):
        text = f"{arm} ({what}) n={len(got[arm])}"
        for key in ("decode", "device", "blend"):
            m = means[arm, key] = mean(got[arm], key)
            text += f" {key} " + (f"{m[0]:.2f} ({m[1]:.2f}-{m[2]:.2f}) s" if m else "none")
        m = mean(got[arm], "load1")
        parts.append(text + " load1 " + (f"{m[0]:.0f}" if m else "none"))
    diff = "d minus s:"
    for key in ("decode", "device", "blend"):
        a, b = means["d", key], means["s", key]
        diff += f" {key} " + (f"{a[0] - b[0]:+.2f} s" if a and b else "none")
    print("; ".join(parts + [diff]))


if __name__ == "__main__":
    main()
