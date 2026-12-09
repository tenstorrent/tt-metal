"""check1633land.py <out dir> <label>-<clip>=<frames sha256 prefix>...: the landing proof's clip check.

Each clip's record must come from the landing head's tree and carry the frames hash named; prints one line a clip
and PROOF pass or PROOF fail.
"""
import json
import os
import sys

HEAD = os.environ.get("T1633_HEAD", "4b4bad81c4ce")
out, ok = sys.argv[1], True
for pair in sys.argv[2:]:
    clip, want = pair.split("=")
    label = clip.split("-")[0]
    try:
        rec = json.load(open(f"{out}/{label}/{clip}.json"))
    except OSError as e:
        print(f"{clip}: no record ({e})")
        ok = False
        continue
    got, tree = rec["frames_sha256"], rec["tree"]
    same = got.startswith(want) and tree.startswith(HEAD)
    ok &= same
    print(
        f"{clip}: frames {got[:16]} want {want} tree {tree[:12]} bucket {rec['bucket']} call_s {rec.get('call_s')}: {'same' if same else 'DIFFERS'}"
    )
print("PROOF pass" if ok else "PROOF fail")
