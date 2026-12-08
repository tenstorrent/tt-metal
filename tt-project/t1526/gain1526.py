#!/usr/bin/env python3
"""gain1526.py: task 1526's gate, model-free, from the clips' json files (helpers: post1526.py).
  gain1526.py         the gate after chain1526.sh's jobs 1-4, written to <root>/GAIN.txt. Timed clips only (the warm
                      clip is dropped). Arm validity: every timed clip of an arm ran in the arm's bucket (ON 109568,
                      OFF 111616) and each seed's start noise (noise_sha256) is equal in ON and OFF of its scene.
                      Gain line: gain = mean OFF call (mo) - mean ON call (mo) is at least 0.2 s AND larger than the
                      largest of (a) max - min of the 3 timed OFF calls on mo, (b) the same on sc1,
                      (c) |mean OFF (mo) - mean OFF (sc1)|. Last line: `GAIN PASS` or `GAIN MISS`
                      (a MISS also when an arm is not valid or a clip is not there). Exit 0 PASS, 1 MISS.
  gain1526.py dense   after jobs 5-6: the DENSE2 arms (flashld-*, bucket 110592) beside ON and OFF, written to
                      <root>/DENSE.txt; no verdict.
Root: /home/smarton/fasth3/data/t1526 (T1526_ROOT replaces it, for the unit tests).
"""
import sys

from post1526 import clips, forwards, write

SEEDS = {"mo": (44, 42, 43), "sc1": (43, 44, 45)}
BUCKET = {"flashon": 109568, "flashoff": 111616, "flashld": 110592}
MIN_GAIN = 0.2


def arm(kind, scene, lines):
    """Prints the arm's timed clips; returns (calls or None when one is missing, problems, noise per seed)."""
    label, want = f"{kind}-{scene}", BUCKET[kind]
    rows, bad, calls, noise = clips(label), [], [], {}
    lines.append(f"{label} (bucket {want}):")
    for seed in SEEDS[scene]:
        tok = f"{scene}s-n362-f6-t-s{seed}"
        j = rows.get(tok)
        if j is None:
            bad.append(f"{label}: no timed clip {tok}")
            lines.append(f"  {tok}: no clip kept")
            continue
        if j.get("bucket") != want:
            bad.append(f"{label} {tok}: bucket {j.get('bucket')} (seen {j.get('buckets_seen')}), not {want}")
        calls.append(float(j["call_s"]))
        noise[seed] = j.get("noise_sha256") or None
        lines.append(
            f"  {tok}: call_s {j['call_s']:.3f}  forwards {' '.join(f'{x:.3f}' for x in forwards(j)) or 'not recorded'}  bucket {j.get('bucket')} ({j.get('bucket_from')})"
            f"  job {j.get('job')}  load1 {(j.get('host') or {}).get('load1', float('nan')):.1f}  noise {str((noise[seed] or {}).get('video'))[:12]}"
        )
    if len(calls) == len(SEEDS[scene]):
        lines.append(f"  mean call_s {sum(calls) / len(calls):.3f}  min {min(calls):.3f}  max {max(calls):.3f}  max-min {max(calls) - min(calls):.3f}")
        return calls, bad, noise
    return None, bad, noise


def mean(x):
    return sum(x) / len(x)


def gate():
    lines = ["GAIN (task 1526): 15 s Flash from text at 1344x768, 6 forwards, 3 timed clips an arm (warm clip dropped)"]
    calls, bad, noise = {}, [], {}
    for scene in ("mo", "sc1"):
        for kind in ("flashoff", "flashon"):
            calls[kind, scene], b, noise[kind, scene] = arm(kind, scene, lines)
            bad += b
        for seed in SEEDS[scene]:
            n_on, n_off = noise["flashon", scene].get(seed), noise["flashoff", scene].get(seed)
            if not n_on or not n_off or n_on != n_off:
                bad.append(f"{scene} seed {seed}: noise_sha256 of ON and OFF not equal or not there")
    lines.append(f"arms valid: {'yes' if not bad else 'NO'}" + "".join(f"\n  {x}" for x in bad))
    ok = not bad and all(calls[k] for k in calls)
    if all(calls[k] for k in (("flashoff", "mo"), ("flashon", "mo"), ("flashoff", "sc1"))):
        off_mo, on_mo, off_sc = calls["flashoff", "mo"], calls["flashon", "mo"], calls["flashoff", "sc1"]
        gain = mean(off_mo) - mean(on_mo)
        a, b, c = max(off_mo) - min(off_mo), max(off_sc) - min(off_sc), abs(mean(off_mo) - mean(off_sc))
        lines.append(f"mean OFF mo {mean(off_mo):.3f}  mean ON mo {mean(on_mo):.3f}  gain (OFF - ON, mo) {gain:.3f} s")
        if calls["flashon", "sc1"]:
            lines.append(f"mean OFF sc1 {mean(off_sc):.3f}  mean ON sc1 {mean(calls['flashon', 'sc1']):.3f}  gain (OFF - ON, sc1) {mean(off_sc) - mean(calls['flashon', 'sc1']):.3f} s (printed, not judged)")
        lines.append(f"(a) max-min OFF mo {a:.3f}  (b) max-min OFF sc1 {b:.3f}  (c) |mean OFF mo - mean OFF sc1| {c:.3f}  largest {max(a, b, c):.3f}")
        lines.append(f"gain >= {MIN_GAIN}: {'yes' if gain >= MIN_GAIN else 'no'}; gain > largest of a, b, c: {'yes' if gain > max(a, b, c) else 'no'}")
        ok = ok and gain >= MIN_GAIN and gain > max(a, b, c)
    else:
        lines.append("no gain line: a timed clip of OFF mo, ON mo or OFF sc1 is not there")
        ok = False
    lines.append("GAIN PASS" if ok else "GAIN MISS")
    write("GAIN.txt", lines)
    return 0 if ok else 1


def dense():
    lines = ["DENSE2 (task 1526): the rung 110592 as a plain rung, no floor (flashld-*), beside OFF and ON; timed clips only"]
    bad = []
    for scene in ("mo", "sc1"):
        m = {}
        for kind in ("flashoff", "flashld", "flashon"):
            c, b, _ = arm(kind, scene, lines)
            bad += b
            m[kind] = mean(c) if c else None
        lines.append(f"{scene} mean call_s: " + "  ".join(f"{k} ({BUCKET[k]}) {'none' if v is None else f'{v:.3f}'}" for k, v in m.items()))
    lines.append(f"arms valid: {'yes' if not bad else 'NO'}" + "".join(f"\n  {x}" for x in bad))
    write("DENSE.txt", lines)
    return 0


if __name__ == "__main__":
    sys.exit(dense() if sys.argv[1:] == ["dense"] else gate())
