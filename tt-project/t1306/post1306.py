"""Task 1306: the reads of the blx04 job(s) that need no CPU reference. CPU only.

 a. that the saves did not change the render: every stage array of this job's arm cpu-both against job 643's (task
    1305, same tree and settings) byte for byte; the state after forward 1 is the deciding pair (RULE-BLOCKS.txt).
 b. device-only rows, NOT a comparison and naming no block: per saved point (E, B0..B49) and row class the norm and
    n_k = |D_k| / |D_(k-1)|; 'falls' under 0.67, 'jumps' over 1.5, else 'steady' (RULE-BLOCKS.txt's lines).
 No time figure is read or written. Usage: post1306.py <post folder> [--no-note]
"""
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

torch.set_num_threads(4)
Q = Path(os.environ.get("T1306_Q", "/home/smarton/fasth3/data/t1306"))  # T1306_Q: the self-test's stand-in folder
J643 = "/home/smarton/fasth3/data/t1305/out/pin/pin-cpu-both-s44"
OURS = {"pin": str(Q / "out/pin/pin-cpu-both-s44"), "pin2": str(Q / "out/pin2/pin2-cpu-both-s44")}
BL = Q / "blocks/dev"
POST = Path(sys.argv[1])
POST.mkdir(parents=True, exist_ok=True)
RANGES = {"text": (0, 2288), "picture": (2288, 4304), "audio": (4304, 4830), "video": (4830, 52206)}  # the job's packed layout
CLASSES = ("video", "picture", "audio", "text")
res = {"note": "device only: not a comparison with the CPU; names no block"}


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()[:16]


def f64(x):
    return np.asarray(x, dtype=np.float64).ravel()


def close(a, b):  # how close when not byte-equal: |a - b| / |b| and the correlation
    a, b = f64(a), f64(b)
    if a.shape != b.shape:
        return {"shapes": [list(a.shape), list(b.shape)]}
    d = float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-30))
    a0, b0 = a - a.mean(), b - b.mean()
    return {"rel_l2": d, "pcc": float(a0 @ b0 / max(np.sqrt((a0 @ a0) * (b0 @ b0)), 1e-30))}


def equal(label, base):  # a.
    out = {"arrays": {}, "equal": [], "differ": [], "missing": []}
    for ref in sorted(Path(J643).parent.glob(Path(J643).name + ".st-*.npy")):
        key = ref.name.split(".st-")[1][:-4]
        mine = Path(f"{base}.st-{key}.npy")
        if not mine.exists():
            out["missing"].append(key)
            continue
        a, b = np.load(mine, allow_pickle=False), np.load(ref, allow_pickle=False)
        same = a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()
        row = {"equal": bool(same), "shape": list(a.shape), "sha256": hashlib.sha256(a.tobytes()).hexdigest()[:16],
               "job643_sha256": hashlib.sha256(b.tobytes()).hexdigest()[:16]}
        if not same:
            row.update(close(a, b))
        out["arrays"][key] = row
        out["equal" if same else "differ"].append(key)
    for ext in ("yuv", "aud.npy"):
        mine, ref = Path(f"{base}.{ext}"), Path(f"{J643}.{ext}")
        if mine.exists() and ref.exists():
            out[ext] = {"equal": sha(mine) == sha(ref), "sha256": sha(mine), "job643_sha256": sha(ref)}
    fw = [out["arrays"].get(k, {}).get("equal") for k in ("fwd1-video", "fwd1-audio")]
    out["forward_1_state_bit_equal"] = None if None in fw else bool(all(fw))
    return out


def classes(n_rows):  # row sets of the four classes, from the job's own layout files where they are on disk
    info, sets = {"from": "the packed ranges (text | picture | audio | video)"}, {k: np.arange(*v) for k, v in RANGES.items()}
    try:
        meta = sorted(BL.glob("meta-job*.json"))
        lay = json.loads(meta[0].read_text())["layout"]
        nc = int(lay["num_condition_video_rows"])
        vi = np.load(BL / "layout-video_indices.npy", allow_pickle=False).ravel()
        ai = np.load(BL / "layout-audio_indices.npy", allow_pickle=False).ravel()
        ti = np.load(BL / "layout-text_indices.npy", allow_pickle=False).ravel()
        own = {"text": ti, "audio": ai}
        if len(vi) == 47376 + nc:
            own.update(picture=vi[:nc], video=vi[nc:])
        else:
            rest = np.setdiff1d(np.arange(int(lay["sequence_length"])), np.concatenate([ti, ai, vi]))
            own.update(picture=rest, video=vi)
        info = {"from": "the job's layout files", "counts": {k: int(len(v)) for k, v in own.items()}, "sequence_length": int(lay["sequence_length"]),
                "equal_to_packed_ranges": {k: bool(np.array_equal(np.sort(own[k]), sets[k])) for k in sets}}
        if all(len(own[k]) for k in sets) and max(int(v.max()) for v in own.values()) < n_rows:
            sets = {k: np.sort(v) for k, v in own.items()}
        else:
            info["from"] = "the packed ranges (the layout files did not give four classes inside the saved rows)"
    except Exception as e:  # noqa: BLE001
        info["layout_read"] = f"{type(e).__name__}: {e}"[:200]
    return sets, info


def norms(path, sets):  # per class |D| over all values, from the device's bf16 bit patterns
    a = np.load(path, allow_pickle=False)
    t = torch.from_numpy(a)
    x = t.view(torch.bfloat16).float() if a.dtype == np.int16 else t.float()
    sq = (x.double() ** 2).sum(dim=1).numpy()
    out = {k: float(np.sqrt(sq[v].sum())) for k, v in sets.items()}
    out["finite"] = bool(torch.isfinite(x).all())
    out["padding"] = float(np.sqrt(sq[RANGES["video"][1]:].sum()))
    return out, list(a.shape), str(a.dtype)


def device_rows():  # b.
    pts = [("E", BL / "E.npy")] + [(f"B{k}", BL / f"B{k:02d}.npy") for k in range(50)]
    have = [(n, p) for n, p in pts if p.exists()]
    out = {"saved": [n for n, _ in have], "missing": [n for n, p in pts if not p.exists()], "rows": [], "words": {}}
    if not have:
        return out
    sets, info = classes(np.load(have[0][1], mmap_mode="r", allow_pickle=False).shape[0])
    out["classes"] = info
    prev = None
    for name, p in have:
        n, shape, dtype = norms(p, sets)
        row = {"point": name, "shape": shape, "dtype": dtype, "norm": {k: n[k] for k in CLASSES}, "finite": n["finite"], "padding_norm": n["padding"]}
        if prev is not None:
            row["against"] = prev["point"]
            row["n"] = {k: (n[k] / prev["norm"][k] if prev["norm"][k] > 0 else None) for k in CLASSES}
            row["word"] = {k: ("-" if v is None else "falls" if v < 0.67 else "jumps" if v > 1.5 else "steady") for k, v in row["n"].items()}
        out["rows"].append(row)
        prev = row
    for k in CLASSES:
        out["words"][k] = {w: [r["point"] for r in out["rows"] if r.get("word", {}).get(k) == w] for w in ("falls", "jumps")}
    return out


def table(d):
    L = ["DEVICE-ONLY ROWS of task 1306: NOT a comparison with the CPU; they name no block (RULE-BLOCKS.txt).",
         "Forward 1 of the LightX2V reference clip (base H3 + LightX2V reference adapter v1.0 768p, case ex4, seed 44, 1344x768,",
         "158 frames, blx04, arm cpu-both of task 1305). n = |D_k| / |D_(k-1)| over all values of the class (E for block 0);",
         "'falls' n < 0.67, 'jumps' n > 1.5, else 'steady'. Read on the device's bf16 values, whole rows.",
         f"row classes from {d.get('classes', {}).get('from')}; saved {len(d['saved'])} of 51 points; missing: {', '.join(d['missing']) or 'none'}", "",
         f"{'point':6} {'against':7} " + " ".join(f"{k + ' norm':>14} {'n':>6} {'':6}" for k in CLASSES)]
    for r in d["rows"]:
        cells = []
        for k in CLASSES:
            n = r.get("n", {}).get(k)
            cells.append(f"{r['norm'][k]:14.2f} {('%6.3f' % n) if n is not None else '     -'} {r.get('word', {}).get(k, ''):6}")
        L.append(f"{r['point']:6} {r.get('against', '-'):7} " + " ".join(cells) + ("" if r["finite"] else "  NOT FINITE"))
    for k in CLASSES:
        w = d["words"].get(k, {})
        L.append(f"{k} rows: falls at {', '.join(w.get('falls', [])) or 'no saved block'}; jumps at {', '.join(w.get('jumps', [])) or 'no saved block'}")
    return "\n".join(L) + "\n"


res["bit_equal"] = {label: equal(label, base) for label, base in OURS.items() if Path(base + ".json").exists() or Path(base + ".st-fwd1-video.npy").exists()}  # the stage files are on disk from forward 1's end
res["meta"] = {}
for m in sorted(BL.glob("meta-job*.json")):
    j = json.loads(m.read_text())
    res["meta"][m.name] = {k: j.get(k) for k in ("job", "kept", "not_kept", "skipped", "errors", "prologue_call_of_forward_1", "prologue_calls_before_step_1",
                                                  "prologue_calls", "forward_1_seen", "hidden", "keep", "fit", "patched", "called_again", "layout")}
res["device_only"] = device_rows()
(POST / "post1306.json.tmp").write_text(json.dumps(res, indent=1))
(POST / "post1306.json.tmp").replace(POST / "post1306.json")
(POST / "DEVICE-ONLY.txt.tmp").write_text(table(res["device_only"]))
(POST / "DEVICE-ONLY.txt.tmp").replace(POST / "DEVICE-ONLY.txt")

d = res["device_only"]
parts = []
for label, b in res["bit_equal"].items():
    fw = b["forward_1_state_bit_equal"]
    how = ""
    if fw is False:
        v = b["arrays"].get("fwd1-video", {})
        how = f" (video rows rel L2 {v.get('rel_l2', float('nan')):.2e}, PCC {v.get('pcc', float('nan')):.6f} against job 643's)"
    parts.append(f"{label}: state after forward 1 {'bit-equal to' if fw else 'not saved against' if fw is None else 'NOT bit-equal to'} job 643's arm cpu-both{how}; "
                 f"{len(b['equal'])} of {len(b['equal']) + len(b['differ']) + len(b['missing'])} stage arrays byte-equal"
                 + (f", differ: {', '.join(b['differ'][:8])}" if b["differ"] else "") + (f", clip bytes {'equal' if b['yuv']['equal'] else 'differ'}" if "yuv" in b else ""))
errs = sum(len(m.get("errors") or []) for m in res["meta"].values())
words = "; ".join(f"{k} rows fall at {', '.join(d['words'][k]['falls']) or 'none'} and jump at {', '.join(d['words'][k]['jumps']) or 'none'}" for k in CLASSES if k in d["words"])
note = (f"task #1306 device job read, device only (NOT a comparison, names no block): {' | '.join(parts) or 'no clip record'}. "
        f"Forward 1 saves: E {'yes' if 'E' in d['saved'] else 'no'}, blocks {len([s for s in d['saved'] if s != 'E'])} of 50"
        + (f" (missing {', '.join(d['missing'][:12])}{' ...' if len(d['missing']) > 12 else ''})" if d["missing"] else "") + f", save errors {errs}. "
        f"Norm against the block's input ('falls' under 0.67, 'jumps' over 1.5): {words or 'no rows'}. Table: {POST / 'DEVICE-ONLY.txt'}")
(POST / "note.txt").write_text(note + "\n")
print(note)
if "--no-note" not in sys.argv:
    try:
        subprocess.run(["ttp", "note", note[:1900]], cwd="/home/smarton/fasth3/tt-metal", timeout=60, check=False)
    except Exception as e:  # noqa: BLE001
        print("note not sent:", e)
