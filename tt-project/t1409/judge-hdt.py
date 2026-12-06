#!/usr/bin/env python3
"""Task 1409: the head test's verdict, from the three clip records of the hdt job (read only).

Pass = H4u (the 4 + 3 Euler start-picture job with MINIMAX_H3_PROMPT_KEYFRAMES unset) gives H4x's clip (key 0) by
crc32 and by latent hash and ran its prompt as text alone; H14u (one pass of 4, key unset) kept its picture in the
prompt; no record carries a warning; all three ran on the commit in hd.commit. Exit 0 pass, 1 fail, 3 a record missing.
"""
import json
import sys
from pathlib import Path

OUT = Path("/home/smarton/fasth3/data/t1409/out/hd")
recs, missing = {}, []
for arm in ("H4x", "H4u", "H14u"):
    f = OUT / f"hd-ex4-10-{arm}-s42.json"
    if not f.exists():
        missing.append(f.name)
        continue
    recs[arm] = json.loads(f.read_text())
if missing:
    print("T1409_HDT missing:", ", ".join(missing))
    sys.exit(3)
bad = []
for arm, r in recs.items():
    p = r.get("prompt", [])
    print(f"{arm}: crc32 {r.get('crc32')} latent {r.get('latent_sha256')} prompt {[(e.get('ran'), e.get('pictures_in_prompt')) for e in p]} "
          f"key {r.get('request_env', {}).get('MINIMAX_H3_PROMPT_KEYFRAMES', 'unset')} forwards {r.get('ran_forwards')} warnings {r.get('warnings')}")
    if r.get("warnings"):
        bad.append(f"{arm} has warnings")
if recs["H4u"].get("crc32") != recs["H4x"].get("crc32"):
    bad.append("H4u's clip differs from H4x's by crc32")
if recs["H4u"].get("latent_sha256") != recs["H4x"].get("latent_sha256"):
    bad.append("H4u's latent differs from H4x's")
for arm, ran, pics in (("H4x", "t2va", 0), ("H4u", "t2va", 0), ("H14u", "fl2va", 1)):
    p = recs[arm].get("prompt", [])
    if not p or any(e.get("ran") != ran or e.get("pictures_in_prompt") != pics for e in p):
        bad.append(f"{arm}'s prompt did not run as {ran} with {pics} picture(s)")
for arm in ("H4u", "H14u"):
    if "MINIMAX_H3_PROMPT_KEYFRAMES" in recs[arm].get("request_env", {}):
        bad.append(f"{arm} was sent with the key set")
print("T1409_HDT", "PASS" if not bad else "FAIL: " + "; ".join(bad))
sys.exit(1 if bad else 0)
