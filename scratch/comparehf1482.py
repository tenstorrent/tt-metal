#!/usr/bin/env python3
"""The served 8-step HyperFlow clip on the landing commit (label hffml, chain jh) against its twin of blx04 job 746
on 74d30a3909cd (label hffm4): one JSON line per clip, frames (crc32) and final latent (sha256) equal or not."""
import json, os

HEAD = "/home/smarton/fasth3/data/t1482/hf/out/hffml/hffml-%s.json"
TWIN = "/home/smarton/fasth3/data/t1465/out/hffm4/hffm4-%s.json"
for tok in ("mos-n243-S-t-s44", "mos-n243-S-t-s42"):
    if not os.path.exists(HEAD % tok):
        print(json.dumps({"clip": tok, "head": "not rendered"}))
        continue
    a, b = json.load(open(HEAD % tok)), json.load(open(TWIN % tok))
    print(
        json.dumps(
            {
                "clip": tok,
                "frames_equal": a["crc32"] == b["crc32"],
                "latent_equal": a["latent_sha256"] == b["latent_sha256"],
                "noise_equal": a.get("noise_sha256") == b.get("noise_sha256"),
                "crc32": [a["crc32"], b["crc32"]],
                "render_s": [a.get("render_s"), b.get("render_s")],
            }
        )
    )
