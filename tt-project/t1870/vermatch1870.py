"""task 1870: recompute the rows of the one matched CPU forward (constructed reference, never authors' run) on this host.

    vermatch1870.py <folder with matched-forward00.pt and matched.json> <the device job's dump folder>

Reads the saved forward (v, va) and the device's saved velocities of arms D and R; float64; prints the rows and what
differs from the rows the job itself wrote (matched.json). Writes rows-local.json beside the forward."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

out, dump = Path(sys.argv[1]), Path(sys.argv[2])
N_END, N_VOICE = 2016, 510
filesha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
box = json.loads((out / "matched.json").read_text())
kept = torch.load(out / "matched-forward00.pt", map_location="cpu", weights_only=True)
v, va = kept["v"].double().numpy(), kept["va"].double().numpy()
rows = {"label": "constructed reference", "arm fed": kept["arm"], "seconds": kept["seconds"],
        "matched-forward00.pt file_sha256": filesha(out / "matched-forward00.pt"),
        "matched.json file_sha256": filesha(out / "matched.json"), "shapes": {"v": list(v.shape), "va": list(va.shape)}}
ref = {"v": v[0, N_END:], "a": va[0, N_VOICE:]}
word = {"v": "video", "a": "audio"}
device, scores = {}, {}
for which in "DR":
    for part in "va":
        path = dump / f"{which}-vel-{part}.npy"
        got = np.load(path).astype(np.float64).reshape(ref[part].shape)
        device[which + part] = got
        g, r = got.ravel(), ref[part].ravel()
        scores[f"device {which} target {word[part]} velocity"] = {
            "file_sha256": filesha(path), "rms of device minus reference": float(np.sqrt(np.mean((g - r) ** 2))),
            "relative rms": float(np.linalg.norm(g - r) / np.linalg.norm(r)),
            "cos": float(g @ r / (np.linalg.norm(g) * np.linalg.norm(r))), "rms of reference": float(np.sqrt(np.mean(r ** 2)))}
for part in "va":
    d, r = device["D" + part].ravel(), device["R" + part].ravel()
    scores[f"device D against device R, target {word[part]} velocity"] = {
        "relative rms (over R)": float(np.linalg.norm(d - r) / np.linalg.norm(r)),
        "cos": float(d @ r / (np.linalg.norm(d) * np.linalg.norm(r)))}
    e_d = scores[f"device D target {word[part]} velocity"]["rms of device minus reference"]
    e_r = scores[f"device R target {word[part]} velocity"]["rms of device minus reference"]
    scores[f"reduction of the target {word[part]} error from D to R (1 - E_R / E_D)"] = 1 - e_r / e_d
rows["scores"] = scores
theirs = next((value for key, value in box.items() if key.startswith("scores against the matched forward")), None)
worst, missing = 0.0, []
if isinstance(theirs, dict):
    for name, mine in scores.items():
        other = theirs.get(name)
        pairs = [(mine, other)] if not isinstance(mine, dict) else [(mine[k], (other or {}).get(k)) for k in mine
                                                                     if k not in ("rms of reference",)]
        for a_, b_ in pairs:
            if b_ is None:
                missing.append(name)
            elif isinstance(a_, float):
                worst = max(worst, abs(a_ - b_) / max(abs(a_), 1e-30))
            elif a_ != b_:
                missing.append(f"{name}: {a_} against {b_}")
rows["against the job's own rows"] = {"job wrote rows": isinstance(theirs, dict), "largest relative difference": worst,
                                      "missing or different": missing}
rows["hashes the job recorded"] = {k: box.get(k) for k in ("v sha256 (float32)", "va sha256 (float32)",
                                                           "matched-forward00.pt file_sha256")}
rows["saved forward hashes as the job recorded"] = rows["matched-forward00.pt file_sha256"] == box.get("matched-forward00.pt file_sha256")
(out / "rows-local.json").write_text(json.dumps(rows, indent=1) + "\n")
for name, row in scores.items():
    print(name + ": " + (", ".join(f"{k} {x:.6g}" if isinstance(x, float) else f"{k} {x[:12]}" for k, x in row.items())
                         if isinstance(row, dict) else f"{row:.4f}"))
print("against the job's own rows:", json.dumps(rows["against the job's own rows"]))
print("saved forward hashes as the job recorded:", rows["saved forward hashes as the job recorded"])
