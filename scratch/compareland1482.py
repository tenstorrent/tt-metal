#!/usr/bin/env python3
"""Cell fast-landing: the landing job's records (label v1tl) beside their twins, by crc32 of the frames and the
sha256 of the final latent. usage: compareland1482.py  (reads records only)"""
import json, pathlib

L = pathlib.Path("/home/smarton/fasth3/data/t1482/out/v1tl")
A, B = pathlib.Path("/home/smarton/fasth3/data/t1449/out/v1th"), pathlib.Path(
    "/home/smarton/fasth3/data/t1482/out/v1th"
)
PAIRS = [  # (the head's clip, the twin's folder, the twin's clip, what the pair shows)
    ("ex4fl-10-f3r1-2e-s44", A, "ex4fl-10-f3r1-ec-s44", "default = ec"),
    ("ex4fl-10-f3r1-2e-s42", A, "ex4fl-10-f3r1-ec-s42", "default = ec"),
    ("ex4fl-10-f3r1-2e-s43", A, "ex4fl-10-f3r1-ec-s43", "default = ec"),
    ("ex2fl-10-f3r1-2e-s44", B, "ex2fl-10-f3r1-ec-s44", "default = ec (pan)"),
    ("ex4fl-10-f3r1-eo-s44", A, "ex4fl-10-f3r1-2e-s44", "off = as served"),
    ("ex4fl-10-f3r1-eo-s42", A, "ex4fl-10-f3r1-2e-s42", "off = as served"),
    ("ex4fl-10-f3r1-eo-s43", A, "ex4fl-10-f3r1-2e-s43", "off = as served"),
    ("ex2fl-10-f3r1-eo-s44", B, "ex2fl-10-f3r1-2e-s44", "off = as served (pan)"),
    ("ex4s-10-f8-2p-s44", A, "ex4s-10-f8-2p-s44", "two passes unchanged"),
]
for head, folder, twin, what in PAIRS:
    h, t = L / f"v1tl-{head}.json", folder / f"v1th-{twin}.json"
    if not h.exists() or not t.exists():
        print(json.dumps({"clip": head, "what": what, "missing": [str(p) for p in (h, t) if not p.exists()]}))
        continue
    h, t = json.loads(h.read_text()), json.loads(t.read_text())
    print(
        json.dumps(
            {
                "clip": head,
                "what": what,
                "frames_equal": h["crc32"] == t["crc32"],
                "latent_equal": h["latent_sha256"] == t["latent_sha256"],
                "crc32": [h["crc32"], t["crc32"]],
                "noise_equal": h.get("noise_sha256") == t.get("noise_sha256"),
                "keeps_color": h.get("keeps_color"),
                "warnings": h.get("warnings"),
                "job": h.get("job"),
                "commit": [str(h.get("commit"))[:12], str(t.get("commit"))[:12]],
                "seconds": h.get("seconds", h.get("clip_s")),
            }
        )
    )
