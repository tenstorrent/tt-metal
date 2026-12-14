"""tt-project/t1896/h1896.py <a1 dump> <a3 dump>: check h re-read. Job a1's flag compared the source-table rows of
the mesh's first device with the voice projection of its last device (a tensor split by channel over the mesh), so
it was False by the read. Job a3 (D, R) hashes both on every device. This prints, per arm of a3: its flag, the
devices and the distinct hashes, and whether a3 repeats a1 bit for bit (velocities, projection, first-device table
rows). CPU only; nothing is judged here beyond equal / not equal."""
import hashlib
import json
import pathlib
import sys

import numpy as np

PROJ = "voice projection rows sha256 (first 510, last device)"
PDEV = "voice projection rows sha256 per device (first 510)"
TAB = "source table voice rows after the forward: first row, sha256"
TDEV = "source table voice rows after the forward: sha256 per device"
FLAG = "source table voice rows equal the voice projection read before the forward"


def same(a, b):
    x, y = np.load(a), np.load(b)
    return bool(x.shape == y.shape and x.dtype == y.dtype and x.tobytes() == y.tobytes())


def main(d1, d3):
    m1, m3 = (json.loads((pathlib.Path(d) / "meta.json").read_text())["arms"] for d in (d1, d3))
    ok = True
    for arm, r3 in m3.items():
        r1 = m1.get(arm, {})
        pd, td = r3.get(PDEV) or [], r3.get(TDEV) or []
        row = {
            "flag (table rows = projection on every device)": r3.get(FLAG),
            "devices": [len(pd), len(td)],
            "distinct projection hashes": len(set(pd)),
            "devices where table = projection": sum(1 for a, b in zip(pd, td) if a == b),
            "errors": r3.get("errors"),
            "a3 projection (last device) = a1's": r3.get(PROJ) == r1.get(PROJ),
            "a3 table rows (first device) = a1's": (r3.get(TAB) or [0, 3])[1] == (r1.get(TAB) or [0, 1])[1],
            "a3 audio velocity = a1's (bytes)": same(f"{d1}/{arm}-vel-a.npy", f"{d3}/{arm}-vel-a.npy"),
            "a3 video velocity = a1's (bytes)": same(f"{d1}/{arm}-vel-v.npy", f"{d3}/{arm}-vel-v.npy"),
            "a3 table rows, first device": str((r3.get(TAB) or [0, ""])[1])[:16],
            "a3 projection, first device": str(pd[0] if pd else "")[:16],
        }
        good = bool(row["flag (table rows = projection on every device)"]) and len(pd) == len(td) > 0
        good = good and row["devices where table = projection"] == len(pd) and not row["errors"]
        ok = ok and good and all(v for k, v in row.items() if k.startswith("a3 ") and isinstance(v, bool))
        print(f"H1896 {arm}: " + json.dumps(row))
    print(f"H1896 {'PASS' if ok and m3 else 'FAIL'}: arms {', '.join(m3)}; sha256 of this script's inputs: a1 meta "
          + hashlib.sha256((pathlib.Path(d1) / 'meta.json').read_bytes()).hexdigest()[:16]
          + ", a3 meta " + hashlib.sha256((pathlib.Path(d3) / 'meta.json').read_bytes()).hexdigest()[:16])
    return 0 if ok and m3 else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))
