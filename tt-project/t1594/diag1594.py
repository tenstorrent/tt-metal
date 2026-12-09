#!/usr/bin/env python3
"""Task 1594: read the `diag` of the two clips of one T1594_DIAG=1 job on yyz2-d26u08 and say where they first differ.

Usage: diag1594.py <label> [clip]     (reads the box's json records over plain ssh; touches no device)
The two clips (warm-up `w<clip>` and `<clip>`) are the same request in one process: on blx04 they are byte-equal.
"""
import collections
import json
import subprocess
import sys

BOX, T = "yyz2-d26u08", "/home/smarton/fasth3-d26u08"
label = sys.argv[1]
clip = sys.argv[2] if len(sys.argv) > 2 else "ex4s-n243-f6-e-s44"


def read(name):
    out = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", BOX, f"cat {T}/out/{label}/{label}-{name}.json"],
        capture_output=True, text=True, timeout=60,
    )
    if out.returncode:
        sys.exit(f"DIAG_NO: no record of {name}: {out.stderr.strip()[-200:]}")
    return json.loads(out.stdout)


def odd(sums):  # chips whose sum is not the most common one
    top = collections.Counter(sums).most_common(1)[0][0]
    return [i for i, s in enumerate(sums) if s != top]


w, r = read("w" + clip), read(clip)
dw, dr = w.get("diag") or {}, r.get("diag") or {}
if not dw or not dr:
    sys.exit("DIAG_NO: a record has no diag (was T1594_DIAG=1 passed?)")
for k in ("frames_sha256", "latent_sha256", "audio_sha256", "noise_sha256"):
    print(f"{k[:-7]}: warm-up {str(w.get(k))[:16]} row {str(r.get(k))[:16]} {'equal' if w.get(k) == r.get(k) else 'DIFFER'}")
st = dr.get("selftest") or {}
if "passes" in st:
    flat = [s for p in st["passes"] for s in p]
    print(f"selftest: {len(st['passes'])} passes x {len(st['passes'][0])} chips, {len(set(flat))} distinct sum(s), {st.get('seconds')} s; "
          + "; ".join(f"pass {i}: odd chips {odd(p) or 'none'}" for i, p in enumerate(st["passes"])))
else:
    print("selftest:", json.dumps(st)[:300])
for k in ("prompt_error", "keyframes_error", "step_error"):
    for name, d in (("warm-up", dw), ("row", dr)):
        if k in d:
            print(f"{k} ({name}): {d[k]}")
if "prompt" in dw and "prompt" in dr:
    print(f"prompt rows: {len(set(dw['prompt']))} distinct sum(s) over {len(dw['prompt'])} chips in the warm-up clip (odd chips {odd(dw['prompt']) or 'none'}), "
          f"{len(set(dr['prompt']))} in the row clip (odd chips {odd(dr['prompt']) or 'none'}); between the clips "
          f"{sum(a != b for a, b in zip(dw['prompt'], dr['prompt']))} of {len(dr['prompt'])} chips differ; tags {'equal' if dw.get('tags') == dr.get('tags') else 'DIFFER'}")
print(f"keyframe rows: warm-up {dw.get('keyframes')} row {dr.get('keyframes')} {'equal' if dw.get('keyframes') == dr.get('keyframes') else 'DIFFER'}")
first = None
for kind in ("video", "audio"):
    a, b = dw.get(kind) or [], dr.get(kind) or []
    cells = []
    for i, (x, y) in enumerate(zip(a, b)):
        n = sum(p != q for p, q in zip(x, y))
        cells.append(f"{n}/{len(y)}")
        if n and first is None:
            first = (kind, i + 1, [j for j, (p, q) in enumerate(zip(x, y)) if p != q])
    print(f"{kind} rows after each forward, chips whose sum differs between the clips: {' '.join(cells) or 'none read'}"
          f" (distinct sums per forward in the row clip: {' '.join(str(len(set(y))) for y in b)})")
if first:
    print(f"FIRST_DIFF: {first[0]} rows after forward {first[1]}, on {len(first[2])} chip(s): {first[2][:32]}")
print("DIAG_DONE")
