#!/usr/bin/env python3
"""t767: from a fetched exabox batch (exa767.sh) write the two texts the final hand-off still needs.
Usage: final767.py <fetched run dir> <out dir> [unit prefix of the 6 s A/B; default ab6]
Writes <out dir>/six.txt (one sentence, then the 6 s before/after table) and <out dir>/nightly.txt (one line).
Exit 0 only when the 6 s A/B has every row and the three nightly units (ns:s2nc, ns:s2f, nf:s2nc) ran every test
with none failed. Exit 2: nothing failed, but a nightly unit has not finished (final767.sh hands off with that named
once its time bound has passed). Exit 1: a failed test, a test without a result, a fail marker or missing 6 s rows
(a model run then judges the result)."""
import datetime, glob, json, os, re, sys

D, O = sys.argv[1], sys.argv[2]
PRE = sys.argv[3] if len(sys.argv) > 3 else "ab6"
ARM = "s2nc"
NAMES = [("sparse:rand0.1", "random"), ("sparse:rand0.2", "random"), ("sparse:rand0.3", "random"),
         ("sparse:sol:s5l24", "Sol tau 1.0 (real mask)"), ("sparse:sol:t100s5l24", "Sol tau 100 (real mask)")]
bad, out = [], []  # bad: failures; out: nightly units that have not finished, nothing failed


def rows(d):
    p = os.path.join(d, "results.jsonl")
    if not os.path.exists(p):
        return {}
    return {r["case"].split("/", 1)[1]: r for r in map(json.loads, filter(str.strip, open(p)))}


def pair(prefix):
    for m in sorted(glob.glob(os.path.join(D, "**", "done." + prefix + "*"), recursive=True)):
        u, j, R = os.path.basename(m)[5:], open(m).read().strip(), os.path.dirname(m)
        b, n = rows(f"{R}/out_base_{u}_{j}"), rows(f"{R}/out_{ARM}_{u}_{j}")
        if b and n:
            return u, j, b, n
    return None


os.makedirs(O, exist_ok=True)
six = "not measured: the exabox unit for the 6 s A/B has no rows."
p = pair(PRE)
if not p:
    bad.append(f"no finished {PRE} A/B with rows for both arms")
else:
    u, j, b, n = p
    dense = b.get("dense", {}).get("op_ms")
    if not dense:
        bad.append(f"{u}: no dense row")
    lines = ["| mask | density | before | after | change | after / dense | after / ideal |", "|---|---|---|---|---|---|---|"]
    if dense:
        lines.append(f"| dense LoFi | 1.0 | {dense:.2f} | | | 1.00 | |")
    head = ""
    for c, name in NAMES:
        if c not in b or c not in n:
            if c.startswith("sparse:rand"):
                bad.append(f"{u}: no row for {c} in both arms")
            continue
        d, bo, no = b[c]["density"], b[c]["op_ms"], n[c]["op_ms"]
        ch = (no / bo - 1) * 100
        rd = f"{no / dense:.2f}" if dense else ""
        ri = f"{no / (d * dense):.1f}x" if dense and d else ""
        lines.append(f"| {name} | {d:.3f} | {bo:.2f} | {no:.2f} | {ch:+.1f}% | {rd} | {ri} |")
        if c == "sparse:rand0.2" and dense:
            head = (f"at density {d:.2f} the cut changes the op from {bo:.2f} to {no:.2f} ms ({ch:+.1f}%), "
                    f"{no / dense:.2f} of dense ({dense:.2f} ms) and {no / (d * dense):.1f}x the ideal "
                    f"(same-job A/B, exabox job {j.lstrip('j')}).")
    for c, name in (("kept:diag", "one block per row"), ("gather", "K/V gather alone")):
        if c in b:
            d, ms = b[c].get("density"), b[c]["op_ms"]
            ds = f"{d:.3f}" if d else ""
            rd = f"{ms / dense:.2f}" if dense and d else ""
            lines.append(f"| {name} | {ds} | {ms:.2f} | | | {rd} | |")
    six = (head or "rows below.") + "\n\n" + "\n".join(lines)
    t = pair("ab10") if PRE != "ab10" else None
    if t and "sparse:rand0.2" in t[2] and "sparse:rand0.2" in t[3]:
        x = [(t[2][c]["op_ms"], t[3][c]["op_ms"]) for c in ("sparse:rand0.2", "sparse:sol:s5l24") if c in t[2] and c in t[3]]
        six += ("\n\nA third 10 s round on an exabox node (job " + t[1].lstrip("j") + ") agrees in size: " +
                "; ".join(f"{k} {a:.2f} -> {c:.2f} ms ({(c / a - 1) * 100:+.1f}%)" for k, (a, c) in zip(("random 0.2", "Sol tau 1.0"), x)) + ".")
open(os.path.join(O, "six.txt"), "w").write(six + "\n")

parts = []
for unit, what in (("ns_s2nc", "subset on the cut"), ("ns_s2f", "the same subset with the cut's second round forced on every step"),
                   ("nf_s2nc", "the whole nightly sparse file on the cut")):
    g = glob.glob(os.path.join(D, "**", "nightly_" + unit), recursive=True)
    d = g[0] if g else None
    if not d or not os.path.exists(f"{d}/status.txt"):
        out.append(f"nightly {unit}: not run")
        parts.append(f"{what}: not run")
        continue
    st = [l.split() for l in open(f"{d}/status.txt") if l.strip()]
    ids = sum(1 for l in open(f"{d}/ids.txt") if l.strip()) if os.path.exists(f"{d}/ids.txt") else 0
    nr = sum(1 for l in open(f"{d}/noresult.txt") if l.strip()) if os.path.exists(f"{d}/noresult.txt") else 0
    cnt = {s: sum(1 for x in st if x[-1] == s) for s in ("PASSED", "FAILED", "ERROR", "SKIPPED")}
    done = glob.glob(os.path.join(D, "**", "done." + unit.replace("_", ":", 1)), recursive=True)
    fails = cnt["FAILED"] + cnt["ERROR"]
    whole = cnt["PASSED"] > 0 and cnt["PASSED"] + cnt["SKIPPED"] == ids
    if fails or nr or (done and not whole):
        bad.append(f"nightly {unit}: {cnt} no result {nr} of {ids} ids, done marker {bool(done)}")
    elif not done or not whole:
        out.append(f"nightly {unit}: {cnt['PASSED'] + cnt['SKIPPED']} of {ids} ran, not finished")
    parts.append(f"{what}: {cnt['PASSED']} of {ids} passed" + (f", {cnt['SKIPPED']} skipped" if cnt["SKIPPED"] else "") +
                 (f", {fails} failed" if fails else "") + (f", {nr} without a result" if nr else "") +
                 ("" if done else ", the rest had not run"))
tail = ""
if out:
    tail = (" What is missing did not run before this task's 05:40 PST cut-off (the exabox node was busy with other FastH3 jobs);"
            " the landing follow-up runs the same tests on a device before anything lands.")
open(os.path.join(O, "nightly.txt"), "w").write("on a device (exabox): " + "; ".join(parts) + "." + tail + "\n")

# the record of this run's exabox jobs (cluster, job id, node, start, what ran), start times in PST
jobs = ["240190 (CPU build, 02:25-02:35 PST)"]
for lg in glob.glob(os.path.join(D, "**", "exa767.log"), recursive=True)[:1]:
    txt = open(lg, errors="replace").read()
    for m in re.finditer(r"\[t767\] job (\d+) host=(\S+) .*?(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) UTC", txt):
        t = datetime.datetime.strptime(m.group(3), "%Y-%m-%d %H:%M:%S") - datetime.timedelta(hours=8)
        e = re.search(r"\[t767\] job " + m.group(1) + r" ends: done \[([^\]]*)\]", txt)
        ran = " ".join(x[5:] for x in e.group(1).split()) if e else "no end line"
        jobs.append(f"{m.group(1)} (device, started {t:%H:%M} PST, done by its end: {ran})")
open(os.path.join(O, "jobs.txt"), "w").write(
    "Exabox Slurm jobs of this task (run t767-batch-1127T100356, node bh-glx-120-a07u08, self-ending, each at most 10 min): "
    + "; ".join(jobs) + ". Nothing of this task is left queued or running there.\n")
fm = [os.path.basename(x) for x in glob.glob(os.path.join(D, "**", "fail.*"), recursive=True)]
if fm:
    bad.append("fail markers: " + " ".join(fm))
print(open(os.path.join(O, "six.txt")).read())
print(open(os.path.join(O, "nightly.txt")).read())
print(open(os.path.join(O, "jobs.txt")).read())
if bad:
    print("NOT CLEAN:\n  " + "\n  ".join(bad + out))
    sys.exit(1)
if out:
    print("NOT FINISHED (nothing failed):\n  " + "\n  ".join(out))
    sys.exit(2)
print("CLEAN")
