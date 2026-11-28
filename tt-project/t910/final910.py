#!/usr/bin/env python3
"""Task 910: print the final hand-off (JSON) from the pre-check verdicts and the removal record. Run by finish.sh.

usage: final910.py <committed|uncommitted> <node>...
"""
import glob
import json
import os
import re
import sys

T = "tt-project/t910"
D = "/home/smarton/fasth3/data/exabox"
TARGETS = "tree:t772b src:t417 src:t482 src:t496 jit:t772b jit:t769b jit:t789 jit:t789b jit:t791 jit:t793 jit:t794 jit:t806".split()
STATES = ("GONE", "PARTIAL", "INUSE", "LOCKED", "REFUSE", "NOQUEUE")
PATH = {"tree": "trees/%s", "src": "%s/src", "jit": "jit/%s"}


def pst(hh, mm):  # the records' clock is UTC, all on the evening of 11-27 PST
    return "%02d:%s PST" % ((int(hh) - 8) % 24, mm)


def n(x):
    return "unknown" if x is None else f"{x:,}"


last, gain, first_free, last_free, first_at, last_at, slices = {}, {}, None, None, None, None, 0
for line in open(f"{T}/removed.txt"):
    m = re.match(r"(\d\d):(\d\d):\d\dZ (\S+) try=\d+ rc=\d+ (.*)", line)
    if not m:
        continue
    hh, mm, target, rest = m.groups()
    word = (rest.split() or ["?"])[0]
    last[target] = word if word in STATES else "no answer"
    slices += 1
    before = re.search(r"free_before=(\d+)", rest)
    after = re.search(r"free_after=(\d+)", rest)
    if before and first_free is None:
        first_free, first_at = int(before.group(1)), pst(hh, mm)
    if after:
        last_free, last_at = int(after.group(1)), pst(hh, mm)
gone = [t for t in TARGETS if last.get(t) == "GONE"]
left = [(t, last.get(t, "not started")) for t in TARGETS if last.get(t) != "GONE"]
committed = sys.argv[1] == "committed"

rows, jobs, passed, with_job = [], [], 0, 0
for node in sys.argv[2:]:
    v = open(f"{T}/stage-{node}.verdict").read().strip()
    job = re.search(r"jobs? ([\d,]+)", v)
    huge = re.search(r"HugePages_Total: (\d+) HugePages_Free: (\d+)", v)
    mem = re.search(r"only \d+ G of host memory available \(need \d+ G\)", v)
    state = re.search(r"Slurm shows it \[([\w+*~#$@^-]+)\]", v)
    if v.startswith("PASS"):
        res, passed = "passed and added", passed + 1
    elif huge:
        res = f"{huge.group(2)} of {huge.group(1)} hugepages free"
    elif mem:
        res = mem.group(0)
    elif state:
        res = f"{state.group(1)} at its turn, no job submitted"
    else:
        res = v[:200]
    with_job += bool(job)
    rows.append(f"{node} ({'job ' + job.group(1) if job else 'no job'}): {res}")
    for kind in ("check", "warm", "stage"):
        f = f"{T}/{kind}-{node}.run"
        if not os.path.exists(f):
            continue
        run = open(f).read().strip()
        ids = sorted(re.sub(r".*job-(\d+)\.rc", r"\1", p) for p in glob.glob(f"{D}/{run}/job-*.rc"))
        sub = re.search(r"-\d{4}T(\d\d)(\d\d)\d\d$", run)
        end = re.search(r"T(\d\d):(\d\d):\d\dZ", open(f"{D}/{run}/run.rc").read()) if os.path.exists(f"{D}/{run}/run.rc") else None
        jobs.append(
            f"exabox job {','.join(ids) or 'none'} on {node}, run {run}, submitted {pst(*sub.groups()) if sub else '?'}, "
            f"over {pst(*end.groups()) if end else '?'} 11-27, "
            + {"check": "pre-check (CPU only, no device use)", "warm": "cold-start step (no device use)", "stage": "stage job"}[kind]
        )
changes = ", ".join(re.findall(r"recorded #(\d+)", open(f"{T}/ledger.log").read()))

summary = (
    f"Node pre-checks first: of the idle Blackhole galaxy nodes at 18:44 PST 11-27, 25 had been pre-checked by #878 in "
    f"the 2.5 h before and none had passed (not repeated), 9 are drained by admins and were not touched, and the 3 left "
    f"were pre-checked one at a time: {'; '.join(rows)}. {passed} passed, so no node was added and no job was moved. "
    f"Inode clean-up second: {len(gone)} of {len(TARGETS)} targets removed in {slices} slices under the exabox lock "
    f"(tree t772b with its state files, the src trees of October folders t417, t482 and t496 with their scripts, logs, "
    f"results and bundles kept, and the kernel caches of 8 trees that are gone); /data had {n(first_free)} free inodes "
    f"at {first_at} and {n(last_free)} at {last_at} after the last slice, while other tenants kept using it. "
    + (f"Not removed: {', '.join(f'{t} ({w})' for t, w in left)}. " if left else "")
    + "Kept: trees t764tip, t767, t769, t772, t847, t871, their kernel caches (key-bb82109aee38.*, t764tip, t769, t772, "
    "t767_*), t48, cpm-cache, uv-cache, python_env, vbench_env, models, nodes. "
    f"Machine changes: {changes}. Slurm jobs of this task: {'; '.join(jobs) or 'none'}; none of ours from it is left in the queue. "
    + ("The state files are committed; tp-commit --check lists none of mine." if committed else "The state files could not be committed (tp-commit failed): see the follow-up.")
)
followups = [
    {
        "title": "Exabox /data is out of inodes for every tenant: tell the user and exabox's admins",
        "spec": (
            "Exabox's shared /data (NFS 10.32.13.1:/data, 400,602,352 inodes) is 100% used and its free count fell from "
            "529,566 at 18:07 PST 11-27 to 319,577 at 18:49 PST, about 12,000 a minute at the end; FastH3 has now removed "
            f"what it can spare (tasks #878 and #910; {n(last_free)} free at {last_at}). FastH3's own use is small beside "
            "400M, so the fix is with the other tenants or the admins. #878 proposed this follow-up and no open task "
            "carries it. Tell the user (an outage risk for every exabox job: a job that cannot create a file fails) with "
            "the numbers from tt-project/t910/removed.txt, and ask who runs exabox to raise it there. Read-only check: "
            "tt-project/harness/bin/fasth3-exabox-conn ssh 'df -i /data'."
        ),
    },
    {
        "title": "exabox: no FastH3 device node is usable until an admin resets bh-glx-120-a07u02 and a07u08 or frees hugepages elsewhere",
        "spec": (
            "State at 18:49 PST 11-27: bh-glx-120-a07u02 (.bad since 17:57 PST, 8 chips read 0xffffffff) and "
            "bh-glx-120-a07u08 (keep-off, same fault) need a reset by the cluster's admins; bh-glx-120-a06u08 is in "
            "other tenants' jobs; every other idle Blackhole node that is not drained failed the pre-check (0 of 1412 "
            "hugepages free: only root changes that), verdicts in tt-project/t878/stage-*.verdict and "
            "tt-project/t910/stage-*.verdict. Nine more idle nodes are drained by admins and must not be used "
            "(bh-glx-120-b03u08, b08u02, b10u02, bh-glx-110-a09u02, a09u14, a02u02, a03u02, a04u08, a05u08). A later "
            "pre-check round (tt-project/t910/stage.sh <node>..., after deleting that node's verdict and run files) is "
            "worth it only after a node's state changed: a reboot, a new hugepage setup, or a drain lifted."
        ),
    },
]
if not committed:
    followups.append(
        {
            "title": "t910: commit the state files",
            "spec": "In /home/smarton/fasth3/tt-metal run tt-project/harness/bin/tp-commit 'tt-project: t910 state files' on the "
            "uncommitted files under tt-project/t910/, then tt-project/harness/bin/tp-commit --check.",
        }
    )
print(
    json.dumps(
        {
            "status": "done",
            "summary": summary,
            "artifacts": [
                f"{T}/NOTES.md",
                f"{T}/removed.txt",
                f"{T}/ledger.log",
                f"{T}/stage.sh",
                f"{T}/rm910.sh",
                f"{T}/run910.sh",
                f"{T}/finish.sh",
                f"{T}/final910.py",
            ]
            + sorted(glob.glob(f"{T}/stage-*.verdict")),
            "metrics": {
                "nodes_prechecked": with_job,
                "nodes_passed": passed,
                "nodes_added": passed,
                "nodes_drained_not_touched": 9,
                "targets_removed": len(gone),
                "targets_total": len(TARGETS),
                "rm_slices": slices,
                "free_inodes_first_slice": first_free,
                "free_inodes_last_slice": last_free,
                "free_inodes_1844pst": 378549,
                "machine_changes": changes,
            },
            "outcome": "kept",
            "tried": [
                {
                    "title": "pre-check of the 3 idle, undrained Blackhole nodes #878 had not tested",
                    "outcome": "kept" if passed else "rejected",
                    "result": f"{passed} of {len(rows)} passed: " + "; ".join(rows),
                },
                {
                    "title": "remove tree t772b, the src trees of t417/t482/t496 and 8 kernel caches of removed trees",
                    "outcome": "kept",
                    "result": f"{len(gone)} of {len(TARGETS)} removed; free inodes {n(first_free)} at {first_at} -> {n(last_free)} at {last_at}",
                },
            ],
            "no_push": "notes, drivers and state files only",
            "followups": followups,
        }
    )
)
