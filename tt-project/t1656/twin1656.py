"""t1656: the twin table of one clip A against one or more clips B of the same request (the records' sha256 fields and
the latent PCC of /home/smarton/fasth3/data/t1634/prime/pcc.py: float64 np.corrcoef of the .rows.npy, max |d|).
Usage: python -I twin1656.py <title> <A folder> <A clip name> <B folder> <B clip name> [<B folder> <B clip name>]...
A missing file is said in the table; nothing is judged beyond the criterion printed at the top."""
import json
import sys
from pathlib import Path

import numpy as np

CRITERION = """\
How a lane twin match was defined when the lanes were set up (tt-project/t1603/NOTES.md, the lines on parity:
"seed 44 again there unless the lane's proof clip matched blx04 byte for byte"; "READY file of task 1593, proof clip
equal to blx04 byte for byte"; the compare was tt-project/t1593/cmp1593.py):
  the same request on the same code gives the same bytes: equal noise sha256 (video and audio), equal latent sha256,
  equal frames sha256 and equal audio sha256. MATCH = all five equal. The latent PCC and max |d| are posted beside
  for a clip that is not equal; they are not the criterion.
"""
KEYS = [
    ("noise video", lambda r: (r.get("noise_sha256") or {}).get("video")),
    ("noise audio", lambda r: (r.get("noise_sha256") or {}).get("audio")),
    ("latent", lambda r: r.get("latent_sha256")),
    ("frames", lambda r: r.get("frames_sha256")),
    ("audio", lambda r: r.get("audio_sha256")),
]
REQ = ["seed", "forwards", "grid", "request", "model", "dynamic_length", "frames_shape", "decode_geometry", "bucket"]
SHOW = ["job", "tree", "overlay_commit", "factored_env", "factored_wide_env", "agmm_mode_env"]


def load(folder, clip):
    p = Path(folder) / f"{clip}.json"
    return json.loads(p.read_text()) if p.exists() else None


def main(argv):
    title, (fa, ca), rest = argv[0], argv[1:3], argv[3:]
    print(f"TWIN: {title}\n")
    print(CRITERION)
    a = load(fa, ca)
    print(f"A = {fa}/{ca}" + ("" if a else "   NO RECORD"))
    if a:
        print("    " + ", ".join(f"{k}={a.get(k)}" for k in SHOW))
        print("    pins: " + json.dumps(a.get("pins"))[:400])
    for fb, cb in zip(rest[::2], rest[1::2]):
        b = load(fb, cb)
        print(f"\nB = {fb}/{cb}" + ("" if b else "   NO RECORD"))
        if not (a and b):
            print("    not compared: a record is missing")
            continue
        print("    " + ", ".join(f"{k}={b.get(k)}" for k in SHOW))
        print("    pins: " + json.dumps(b.get("pins"))[:400])
        diff = [k for k in REQ if a.get(k) != b.get(k)]
        print(
            "    request fields "
            + ("equal" if not diff else "DIFFER: " + ", ".join(f"{k}: {a.get(k)} / {b.get(k)}" for k in diff))
        )
        eq = []
        for name, get in KEYS:
            x, y = get(a), get(b)
            same = x is not None and x == y
            eq.append(same)
            print(f"    {name:12} {'equal ' if same else 'DIFFER'}  A {str(x)[:16]}  B {str(y)[:16]}")
        ra, rb = Path(fa) / f"{ca}.rows.npy", Path(fb) / f"{cb}.rows.npy"
        if ra.exists() and rb.exists():
            x, y = np.load(ra).astype(np.float64).ravel(), np.load(rb).astype(np.float64).ravel()
            if x.shape == y.shape:
                print(
                    f"    latent PCC {np.corrcoef(x, y)[0, 1]:.8f}  max |d| {np.abs(x - y).max():.6g}  ({x.size} values)"
                )
            else:
                print(f"    latent rows differ in size: {x.size} / {y.size}")
        else:
            print(f"    latent PCC: no rows file ({ra.name}: {ra.exists()}, {rb.name}: {rb.exists()})")
        print(
            "    => "
            + ("MATCH: the five sha256 are equal" if all(eq) else "NO MATCH by the criterion (see the rows above)")
        )
    if "1634" in " ".join(rest):
        print(
            "\nNote on task 1634's clips: fl1634eh2-bal ran MINIMAX_H3_AGMM_MODE=balanced, which this task's base runs"
            "\nby itself on this request; fl1634eh1-base ran without it and is expected to differ. Both were made on an"
            "\nolder tree: a change since then outside the transformer (the video decoder's fidelity, see the git log of"
            "\nmodels/tt_dit) can change the frames where the latent is equal, so read the latent row first."
        )


if __name__ == "__main__":
    main(sys.argv[1:])
