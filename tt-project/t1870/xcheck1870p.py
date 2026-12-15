"""Task 1870: regression cross-check of the bound D and R pair (job 383, tag p1) against job 259 (task 1903's a1).
A hash equal to job 259's is a regression cross-check, never proof of the historical prompt bytes; every mismatch is
listed as it is; only the new bound pair is scored. Reads files only, on the project host, in seconds.
usage: python3 xcheck1870p.py <p1 dump dir> <job259 a1 dir> [out.json]"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

new, old = Path(sys.argv[1]), Path(sys.argv[2])


def sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def cmp(name_new, name_old=None):
    name_old = name_old or name_new
    pn, po = new / name_new, old / name_old
    if not pn.is_file() or not po.is_file():
        return {"file": name_new, "state": "missing", "new": pn.is_file(), "old": po.is_file()}
    a, b = np.load(pn), np.load(po)
    out = {"file": name_new, "new": [list(a.shape), str(a.dtype), sha(a)[:16]], "old": [list(b.shape), str(b.dtype), sha(b)[:16]]}
    out["equal bits"] = bool(a.shape == b.shape and a.dtype == b.dtype and sha(a) == sha(b))
    if a.shape == b.shape and a.dtype.kind == "f":
        x, y = a.astype(np.float64).ravel(), b.astype(np.float64).ravel()
        d = x - y
        out["rel rms of the difference"] = float(np.sqrt((d * d).mean()) / max(np.sqrt((y * y).mean()), 1e-30))
        out["cos"] = float((x * y).sum() / max(np.sqrt((x * x).sum() * (y * y).sum()), 1e-30))
        out["max abs"] = float(np.abs(d).max())
    return out


rows = []
for arm in ("D", "R"):
    for n in ("in-a", "vel-a", "voice-fed"):
        rows.append(cmp(f"{arm}-{n}.npy"))
for q in sorted(old.glob("idx-*.npy")):
    rows.append(cmp(q.name))
mn, mo = json.loads((new / "meta.json").read_text()), json.loads((old / "meta.json").read_text())
out = {"what": "regression cross-check only: never proof of job 259's prompt bytes", "rows": rows}


def find(d, want, path="", acc=None):
    acc = {} if acc is None else acc
    if isinstance(d, dict):
        for k, v in d.items():
            find(v, want, f"{path}/{k}", acc)
    elif isinstance(d, list):
        for i, v in enumerate(d[:64]):
            find(v, want, f"{path}[{i}]", acc)
    elif isinstance(d, str) and len(d) == 64 and all(c in "0123456789abcdef" for c in d):
        if any(w in path.lower() for w in want):
            acc[path] = d
    return acc


for label, want in (("velocity", ("velocity",)), ("prefix", ("prefix",)), ("request", ("request",)), ("layout", ("layout",))):
    hn, ho = find(mn, want), find(mo, want)
    sn, so = set(hn.values()), set(ho.values())
    out[f"{label} hashes in meta"] = {"new": len(sn), "old": len(so), "shared": sorted(h[:16] for h in sn & so), "only new": len(sn - so), "only old": len(so - sn)}
out["velocity paths new"] = {k[-90:]: v[:16] for k, v in list(find(mn, ("velocity",)).items())[:12]}
out["velocity paths old"] = {k[-90:]: v[:16] for k, v in list(find(mo, ("velocity",)).items())[:16]}
text = json.dumps(out, indent=1)
if len(sys.argv) > 3:
    Path(sys.argv[3]).write_text(text + "\n")
print(text)
