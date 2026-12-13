#!/usr/bin/env python3
"""judge1717.py <dir with before/ and after/ results.jsonl> [box]: task 1717's cut-3 pair against its written line.

Line (written before the runs): a first request with a new reference length within 1.0 s of a warm one. Here: in the
after arm (land head 347da6f53d63, tree named in every row), the first a5 clip (first request at rung 79872) against
the second a5 clip of the same process. Also printed: the before arm's same pair, each clip's seconds, forward times
and program cache misses, and whether each clip's frames, sound and latent hashes are the same in both arms.
Prints the rows and one line `VERDICT1717 PASS|FAIL|INCOMPLETE ...`; exit 0 pass, 1 fail, 2 incomplete.
"""
import json, sys

LAND, BASE = "347da6f53d63", "2e1ce1686eb7"
d = sys.argv[1]
box = sys.argv[2] if len(sys.argv) > 2 else "?"
arms = {}
for a in ("before", "after"):
    try:
        arms[a] = [json.loads(l) for l in open(f"{d}/{a}/results.jsonl") if l.strip()]
    except OSError:
        print(f"VERDICT1717 INCOMPLETE no {a}/results.jsonl in {d}")
        sys.exit(2)
clips = {a: [r for r in rows if "total_s" in r] for a, rows in arms.items()}
out, why = [], []
for a, want in (("before", BASE), ("after", LAND)):
    trees = sorted({str(r.get("tree"))[:12] for r in arms[a] if r.get("tree")})
    out.append(f"{a} arm on {box}: tree {','.join(trees) or '?'}")
    if trees != [want]:
        why.append(f"{a} tree is {trees}, not {want}")
    for r in arms[a]:
        if r.get("event") == "warm_rungs" or "asked" in r:
            out.append(f"  warm_rungs: asked {r.get('asked')}, ran {r.get('ran')}, {r.get('warm_s', r.get('s'))} s")
    for i, r in enumerate(clips[a]):
        st = r.get("steps_s") or []
        sec = r.get("sections") or {}
        out.append(
            f"  {i} {r.get('arm')}: {r.get('total_s')} s, rung {r.get('seq_len')}, forwards {[round(x, 2) for x in st]}, "
            f"audio {sec.get('audio') if isinstance(sec, dict) else '?'} s, misses {r.get('program_cache_misses')}, "
            f"load1 {r.get('load1_start')}, frames {str(r.get('frames_sha256'))[:12]}"
        )


def pair(a):
    c = [r for r in clips[a] if r.get("arm") == "a5"]
    return (c[0]["total_s"], c[1]["total_s"]) if len(c) >= 2 else None


pb, pa = pair("before"), pair("after")
if pa is None or pb is None:
    print("\n".join(out))
    print(f"VERDICT1717 INCOMPLETE a5 twice needed in both arms (before {pb}, after {pa})")
    sys.exit(2)
same = diff = 0
for rb, ra in zip(clips["before"], clips["after"]):
    eq = all(rb.get(k) == ra.get(k) and rb.get(k) for k in ("frames_sha256", "audio_sha256", "latent_sha256"))
    same += eq
    diff += not eq
out.append(
    f"first a5 minus warm a5: before {pb[0] - pb[1]:+.2f} s ({pb[0]} against {pb[1]}), after {pa[0] - pa[1]:+.2f} s ({pa[0]} against {pa[1]})"
)
out.append(f"clips with the same frames, sound and latent hashes in both arms: {same} of {same + diff}")
if pa[0] - pa[1] > 1.0:
    why.append(f"after arm's first a5 is {pa[0] - pa[1]:+.2f} s over warm (line: 1.0 s)")
if diff:
    why.append(f"{diff} clips differ between the arms")
print("\n".join(out))
print(
    "VERDICT1717 "
    + (
        "FAIL " + "; ".join(why)
        if why
        else f"PASS first request at a new reference length {pa[0] - pa[1]:+.2f} s against warm on {LAND} (before {pb[0] - pb[1]:+.2f} s), clips equal in both arms"
    )
)
sys.exit(1 if why else 0)
