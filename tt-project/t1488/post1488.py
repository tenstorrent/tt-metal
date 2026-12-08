#!/usr/bin/env python3
"""post1488.py: task 1488's rows, from files only (CPU light). Prints what chain1488.sh keeps as RESULT.txt:
per arm each timed clip's call seconds with the stage split and the host load, then whether frames, audio, final
latents and start noise are byte-identical: ON (flashon1) against task 1474's arm LB (flashlb1, job 993), OFF
(flashoff1) against task 1474's arm D (flashd1, job 756), and the unchanged cells head against base (servedhead1,
servedbase1). Frames: the sha256 each clip's json carries (of the yuv420 bytes the driver kept). Audio: sha256 of the
samples in frames/<clip>.audio.npy. A warm-up clip is no row. Model-free; reads only under data/t1488 and data/t1474.
"""
import hashlib
import json
import statistics as st
import sys
from pathlib import Path

import numpy as np

Q, Q74 = Path("/home/smarton/fasth3/data/t1488/out"), Path("/home/smarton/fasth3/data/t1474/out")
ARMS = [  # name, root, label, what
    ("ON", Q, "flashon1", "head, Flash, served keys (77824 rung and table floor by default)"),
    ("OFF", Q, "flashoff1", "head, Flash, served keys + MINIMAX_H3_AGMM_TABLE_FLOOR=0"),
    ("LB1474", Q74, "flashlb1", "task 1474 arm LB (job 993), the reference of ON"),
    ("D1474", Q74, "flashd1", "task 1474 arm D (job 756), the reference of OFF"),
    ("HEAD", Q, "servedhead1", "head, base pipeline: 8-step HyperFlow and LightX2V, 5 s text"),
    ("BASE", Q, "servedbase1", "base commit, the same job"),
]
PAIRS = [("ON", "LB1474"), ("OFF", "D1474"), ("HEAD", "BASE")]
if sys.argv[1:] == ["15"]:  # chain C: the 15 s first + last pair, and the 10 s clips again on the 15 s head
    ARMS = [
        ("ON15", Q, "flashon15", "head 59c3debd2a7d, Flash 15 s first + last, served keys (rung 113664 and table floor)"),
        ("OFF15", Q, "flashoff15", "the same head + MINIMAX_H3_AGMM_TABLE_FLOOR=0 (rung 120320)"),
        ("ON10C", Q, "flashon10c", "head 59c3debd2a7d, the 10 s first + last clips again"),
        ("ON", Q, "flashon1", "head bd5a77207f8c, 10 s first + last (chain 1)"),
    ]
    PAIRS = [("ON15", "OFF15"), ("ON10C", "ON")]
if len(sys.argv) == 4 and sys.argv[1] == "land":  # chain E: a land head's ON clips against the first tested head's
    ARMS = [
        ("LAND", Q, sys.argv[2], "the land head (my commits on the ltx-rt tip), Flash first + last, served keys"),
        ("REF", Q, sys.argv[3], "the first device-tested head, the same request, seeds and noise"),
    ]
    PAIRS = [("LAND", "REF")]
STAGES = ("encoder", "vae_encode", "denoising", "audio", "vae")
ONLY = "ex4s-n243-f6-e-s"  # of task 1474's 10 s jobs, the first + last clips alone


def clips(root, label):
    out = {}
    for f in sorted((root / label).glob(f"{label}-*.json")):
        clip = f.name[len(label) + 1 : -5]
        if clip.startswith("w") or (root == Q74 and not clip.startswith(ONLY)):
            continue
        j = json.loads(f.read_text())
        a = root / label / "frames" / f"{label}-{clip}.audio.npy"
        j["audio_sha256"] = hashlib.sha256(np.ascontiguousarray(np.load(a)).tobytes()).hexdigest() if a.exists() else None
        out[clip] = j
    return out


def dur(m, k):
    return m[f"{k}:end"] - m[f"{k}:start"] if f"{k}:end" in m and f"{k}:start" in m else 0.0


def eq(a, b, k):
    return "missing" if a.get(k) is None or b.get(k) is None else "same" if a[k] == b[k] else "DIFF"


data = {name: clips(root, label) for name, root, label, _ in ARMS}
print("TIMED CLIPS (seconds; stages enc pic denoise audio decode, rest = call minus stages; load1 = host 1 min load at the clip's end)")
for name, root, label, what in ARMS:
    print(f"{name} = {label}: {what}")
    rows = data[name]
    if not rows:
        print("  no timed clip kept")
    for clip, j in rows.items():
        s = [dur(j["marks"], k) for k in STAGES]
        fw = [b - a for a, b in zip([j["marks"].get("denoising:start", 0.0)] + j["step_t"], j["step_t"])]
        print(
            f"  {clip:<22} job {j.get('job')} call {j['call_s']:6.2f}  enc {s[0]:.2f} pic {s[1]:.2f} denoise {s[2]:6.2f} audio {s[3]:.2f} decode {s[4]:.2f} "
            f"rest {j['call_s'] - sum(s):5.2f}  load1 {j['host']['load1']:.1f}  rows {j.get('latent_shape')}  forwards {' '.join(f'{x:.2f}' for x in fw)}"
            f"  {j.get('rendered_by')}{' first of its kind' if j.get('first_of_kind_in_process') else ''}"
        )
    if len(rows) > 1 and name not in ("HEAD", "BASE"):  # noqa
        c = [j["call_s"] for j in rows.values()]
        print(f"  median call {st.median(c):.2f} (min {min(c):.2f}, max {max(c):.2f}) over {len(c)} clips")
    f = root / label / "load.txt"
    if f.exists():
        keep = [l for l in f.read_text().splitlines() if root == Q or l.split()[0] in ("993", "756")]
        print("  job loads (job, start|end, epoch, 1/5/15 min): " + "; ".join(keep))
print()
print("BYTE COMPARES (sha256)")
for a, b in PAIRS:
    A, B = data[a], data[b]
    n = same = 0
    for clip in sorted(set(A) | set(B)):
        if clip not in A or clip not in B:
            print(f"  {a} vs {b} {clip}: only in {a if clip in A else b}")
            continue
        r = {k: eq(A[clip], B[clip], f"{k}_sha256") for k in ("frames", "audio", "latent", "noise")}
        n += 1
        same += r["frames"] == "same" and r["audio"] == "same"
        print(f"  {a} vs {b} {clip}: frames {r['frames']}, audio {r['audio']}, latents {r['latent']}, noise {r['noise']}; call {A[clip]['call_s']:.2f} | {B[clip]['call_s']:.2f}; rows {A[clip].get('latent_shape')} | {B[clip].get('latent_shape')}")
    print(f"  TOTAL {a} vs {b}: {n} clips in both, frames and audio byte-identical in {same}")
if len(sys.argv) == 4 and sys.argv[1] == "land":  # one line chain1488e.sh's gate reads
    L = data["LAND"]
    c = [j["call_s"] for j in L.values()]
    print(
        "LANDROW trees=%s jobs=%s calls=%s mean=%s load1max=%s"
        % (
            ",".join(sorted({str(j.get("tree")) for j in L.values()})) or "none",
            ",".join(sorted({str(j.get("job")) for j in L.values()})) or "none",
            "/".join(f"{x:.2f}" for x in c) or "none",
            f"{sum(c) / len(c):.2f}" if c else "none",
            f"{max(j['host']['load1'] for j in L.values()):.1f}" if c else "none",
        )
    )
