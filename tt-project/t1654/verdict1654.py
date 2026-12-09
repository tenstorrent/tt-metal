"""Task 1654: read the four proof clips' records and print the two hash proofs.

verdict1654.py <folder holding t1654-{a,b}-{base,head}/>; exit 0 both proofs hold, 5 one fails or a record is missing.
"""
import json
import sys
from pathlib import Path

ROOT = Path(sys.argv[1])
WANT = {"a": ("768x1344", 82688), "b": ("1344x768", 77824)}  # pair: canvas, the rung the head must pack to
ok = True
for pair, (size, rung) in WANT.items():
    recs = {}
    for arm in ("base", "head"):
        label = f"t1654-{pair}-{arm}"
        path = ROOT / label / f"{label}-ex4s-z{size}-n243-f6-e-s44.json"
        if not path.exists():
            print(f"{label}: no record")
            continue
        r = recs[arm] = json.loads(path.read_text())
        print(
            f"{label}: tree {str(r.get('tree'))[:12]} job {r.get('job')} rung {r.get('bucket')} "
            f"frames {r['frames_sha256'][:16]} audio {r['audio_sha256'][:16]} latent {r.get('latent_sha256')} "
            f"call {r.get('call_s'):.2f} s load1 {(r.get('host') or {}).get('load1')}"
        )
    same = len(recs) == 2 and all(recs["base"][k] == recs["head"][k] for k in ("frames_sha256", "audio_sha256"))
    at_rung = len(recs) == 2 and recs["head"].get("bucket") == rung == recs["base"].get("bucket")
    print(
        f"pair {pair} ({size}): frames and audio {'equal' if same else 'DIFFER'}, rung {rung} {'yes' if at_rung else 'NO'}"
    )
    ok = ok and same and at_rung
print("VERDICT", "pass" if ok else "FAIL")
sys.exit(0 if ok else 5)
