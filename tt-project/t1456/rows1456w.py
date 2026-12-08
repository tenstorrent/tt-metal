#!/usr/bin/env python3
"""rows1456w.py <out dir of the swap arm> <post dir> <t1456 dir> <chain name> <full sha>
Task 1456, the swap job on the land head (update of 23:20 PST 12-07): the rows of the note
"ROWS flash land-head fix". Reads the job's own records and pairs.json (made by task 1463's post1463.py pairs,
read only). Writes summary.txt and note2.txt in the post dir. Exit 0 only when every row is as expected."""
import hashlib, json, sys
from pathlib import Path
import numpy as np

O, R, D, N, SHA = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4], sys.argv[5]
REF = Path("/home/smarton/fasth3/data/t1463/out/flashw3c")  # task 1463's job 984 on its head ddc859a8060c
L, H, E = O.name, "hex4s-n243-f8-e-s44", "ex4s-n243-f6-e-s44"
bad, out = [], []


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()[:16]


jobs = sorted(set((D / f"{N}.ran").read_text().split()), key=int)
done = (D / f"{N}.done").read_text().strip()
if done != "0" or len(jobs) != 1:
    bad.append(f"chain {N}: result {done}, jobs {jobs}")
way = json.loads((O / "wayback.json").read_text())
trees = sorted({str(t) for v in way.values() for t in ([v.get("tree")] if not isinstance(v.get("tree"), list) else v["tree"])})
if not trees or any(not SHA.startswith(t[:12]) or len(t) < 12 for t in trees):
    bad.append(f"tree {trees} is not {SHA[:12]}")
for k in ("load-hyperflow", "1-flash", "3-hyperflow", "5-flash"):
    v = way.get(k)
    if not v or v.get("ok") is not True or v.get("problems"):
        bad.append(f"state check {k}: {json.dumps(v)[:200]}")
w = way.get("3-hyperflow", {}).get("now", {})
if w.get("class") != "MiniMaxH3TurboPipeline" or w.get("temb_from_host") is not False or w.get("two_time") != {"gate": 0.25}:
    bad.append(f"way back state {json.dumps(w)[:200]}")
f = [way.get(k, {}).get("now", {}) for k in ("1-flash", "5-flash")]
if any(x.get("temb_from_host") is not True or x.get("two_time") is not None for x in f):
    bad.append("flash state after adopt")
pairs = json.loads((R / "pairs.json").read_text())
row = {}
for k in ("H1-vs-H0", "F2-vs-F1"):
    p = pairs.get(k, {})
    if not (p.get("identical") is True and p.get("latent_identical") is True and p.get("frames") == 243 and p.get("frames_differing") == 0):
        bad.append(f"{k}: {json.dumps(p)[-220:]}")
    ok = p.get("identical") is True and p.get("latent_identical") is True
    row[k] = f"{'bit-identical' if ok else 'NOT identical'} ({p.get('frames_differing')} of {p.get('frames')} lossless frames differ, max abs {p.get('max_abs_diff')}; latents {'identical' if p.get('latent_identical') is True else 'differ'})"
ref = []
for c in (f"{H}-H0", f"{E}-F1", f"{H}-H1", f"{E}-F2"):
    a, b = O / f"{L}-{c}", REF / f"flashw3c-{c}"
    same_l = bool(np.array_equal(np.load(f"{a}.rows.npy"), np.load(f"{b}.rows.npy")))
    sa, sb = sha(f"{a}.mp4"), sha(f"{b}.mp4")
    if not same_l or sa != sb:
        bad.append(f"{c} against job 984: latents identical {same_l}, mp4 {sa} against {sb}")
    ref.append((c[-2:], sa))
last = [x for x in (O / "run.last.log").read_text(errors="replace").splitlines() if x.startswith("=") and "passed" in x]
if not last or " 1 passed" not in last[-1] or "failed" in last[-1]:
    bad.append(f"the driver's end line: {last[-1:]}")
mesh = [x for x in (D / f"{N}.collect.log").read_text(errors="replace").splitlines() if x.startswith("T1205 mesh ok")]
if not mesh:
    bad.append("no mesh proof line in the collect log")
by = {}
for c, s in ref:
    by.setdefault(s, []).append(c)
shas = "; ".join(f"{', '.join(c)} {s}" for s, c in by.items())
note = (
    f"ROWS flash land-head fix (2/2), the swap job on the new head: blx04 job {', '.join(jobs)} (one 600 s preemptable job, tree "
    f"{SHA[:12]}, task #1463's swap arm only: 8-step HyperFlow H0, Flash F1, back to HyperFlow "
    f"H1, Flash F2; 10 s 1344x768, seed 44); the driver's test: 1 passed. Way back to the 8-step HyperFlow, state check after H1: ok "
    f"(class {w.get('class')}, two_time {json.dumps(w.get('two_time'))}, temb_from_host {w.get('temb_from_host')}); state checks at load "
    f"and after each adopt of Flash: ok. H1 against H0: {row['H1-vs-H0']}. F2 against F1: {row['F2-vs-F1']}. Against job 984 of task "
    f"#1463 (head ddc859a8060c): the four clips have identical latents and the same mp4 sha256 ({shas}), so the commit changes no clip. "
    f"Before the submit, on CPU: the job's test collected with GALAXY_MESHES[0], the same object as the device test's MESH_4X8_RING "
    f"((4, 8), id 4x8). Records: {R}."
)
out += [f"task 1456 swap job on {SHA}: chain {N} result {done}, jobs {jobs}, trees {trees}", *(f"{k}: {v}" for k, v in row.items()),
        f"against job 984: {ref}", f"end line: {last[-1:] }", f"mesh: {mesh[-1:]}", f"note part 2: {len(note)} characters"]
if len(note) >= 1100:
    bad.append(f"note part 2 has {len(note)} characters")
out += [f"NOT AS EXPECTED: {b}" for b in bad] or ["every row as expected"]
(R / "summary.txt").write_text("\n".join(out) + "\n")
(R / "note2.txt").write_text(note)
print("\n".join(out))
sys.exit(1 if bad else 0)
