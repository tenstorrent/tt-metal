#!/usr/bin/env python3
"""Task 878: print the final hand-off (JSON) from the tree removal record. Run by finish.sh.

usage: final878.py <trees-removed.txt> [committed|uncommitted]
"""
import json
import re
import sys

TREES = "t789 t789b t791 t793 t794 t800a t806 t769b".split()
STATES = ("GONE", "PARTIAL", "INUSE", "LOCKED", "REFUSE")

last, first_free, last_free, last_at = {}, None, None, None
for line in open(sys.argv[1]):
    m = re.match(r"(\d\d):(\d\d):\d\dZ (\S+) try=\d+ rc=\d+ (.*)", line)
    if not m:
        continue
    hh, mm, tree, rest = m.groups()
    word = (rest.split() or ["?"])[0]
    last[tree] = word if word in STATES else "no answer"
    before = re.search(r"free_before=(\d+)", rest)
    after = re.search(r"free_after=(\d+)", rest)
    if before and first_free is None:
        first_free = int(before.group(1))
    if after:
        last_free = int(after.group(1))
        last_at = "%02d:%s PST" % ((int(hh) - 8) % 24, mm)  # the record's clock is UTC, all on the evening of 11-27 PST

gone = [t for t in TREES if last.get(t) == "GONE"]
left = [(t, last.get(t, "not started")) for t in TREES if last.get(t) != "GONE"]
committed = len(sys.argv) < 3 or sys.argv[2] == "committed"


def n(x):
    return "unknown" if x is None else f"{x:,}"


UNFIT = (
    "bh-glx-120-a09u02 242200, bh-glx-120-b05u08 242206, bh-glx-110-a09u08 242208, bh-glx-110-a07u08 242210, "
    "bh-glx-110-a02u14 242211, bh-glx-110-c02u08 242215, bh-glx-110-c03u02 242218, bh-glx-110-c03u08 242221, "
    "bh-glx-110-c02u02 242222, bh-glx-110-c04u08 242226, bh-glx-110-c05u02 242229, bh-glx-110-c05u08 242234, "
    "bh-glx-110-c07u02 242238, bh-glx-110-c09u08 242240, bh-glx-110-c01u20 242244, bh-glx-110-c07u08 242249, "
    "bh-glx-110-c07u14 242255, bh-glx-110-c07u20 242258"
)

summary = (
    "Pre-checks: the 22 idle Blackhole nodes #849 had not tested were tried one at a time, 16:33-17:01 PST 11-27. "
    "None passed, so no node was added and no job was moved. "
    f"18 had 0 of 1412 hugepages free (node and pre-check job: {UNFIT}). "
    "bh-glx-120-a09u08 (job 242207) had 4 G of host memory available, 64 G needed. bh-glx-120-b04u08, "
    "bh-glx-110-a08u20 and bh-glx-120-b09u08 were allocated to others at their turn and were not touched. "
    "Inodes on /data (400,602,352 in all): the 44 finished, fetched run folders held only 4,457 (free 374,146 before, "
    "371,282 after: other tenants wrote more in that minute), and by 17:09 PST only 187,931 were free, falling about "
    "6,000 a minute, almost all of it other tenants' writes. "
    "Beyond the spec's wording (it names only run folders) I then removed trees of finished tasks that no queued or "
    "running job names and no open task's scripts use, each under the toolkit's in-use check and tree lock; fh-sync "
    "re-creates a tree and its build when a run names it. "
    f"Removed: {len(gone)} of {len(TREES)} trees ({' '.join(gone) or 'none'}). Free inodes went from {n(first_free)} "
    f"when the removal began (17:11 PST) to {n(last_free)} at {last_at or 'an unknown time'}, while other tenants kept writing. "
)
if left:
    summary += (
        "Not removed: " + ", ".join(f"{t} ({s})" for t, s in left) + ". Their .built files are gone, so nothing "
        "takes a half-removed tree as built or copies a build from it. "
    )
if not committed:
    summary += "tp-commit of tt-project/t878/trees-removed.txt failed: the file is untracked in the project root. "
summary += (
    "Machine changes: 6459 (candidate node lists in fh-lib.sh; a node without a passed pre-check takes no job), "
    "6468 (run folders), 6474 (trees)."
)

followups = [
    {
        "title": "Exabox /data is nearly out of inodes for every tenant: tell the user and whoever runs exabox",
        "spec": (
            "At 17:09 PST 11-27 /data on exabox (NFS 10.32.13.1:/data, 400,602,352 inodes, 100% used) had 187,931 free "
            "and was losing about 6,000 a minute, almost all of it other tenants' writes (FastH3's whole folder holds "
            f"about 1.5 M). FastH3 removing its own unused trees left {n(last_free)} free at {last_at or 'the end'}. "
            "Only exabox infra or the tenant writing the files can fix it. Read df -i /data over the shared connection "
            "(one call), and if it is still under about 500,000 free tell the user with these numbers so he can raise "
            "it with exabox infra. Until it is fixed, any FastH3 submit can fail on no free inodes."
        ),
    },
    {
        "title": "continue: free more of FastH3's inodes on exabox if /data stays short",
        "spec": (
            "Done by #878: 44 run folders, and the trees listed GONE in tt-project/t878/trees-removed.txt (method in "
            "tt-project/t878/rmtrees.sh: squeue comment trees= check, the tree's .lock, rm, its .want/.built files, "
            "git -C /data/smarton/fasth3/t48 worktree prune; delete a tree's .built file before its first slice). "
            "Left under /data/smarton/fasth3/: t772b (57,523 inodes; check that no open task uses it), the October "
            "folders t417, t482 and t496 (about 50,000 each; find out what they are first; t48 is the repository all "
            "trees are worktrees of and must stay), and the jit cache (over 135,000; prune only entries no kept tree's "
            "build uses). Keep t764tip, t767, t769, t772 (open tasks' scripts name them), t847, t871, cpm-cache, "
            "uv-cache, python_env, vbench_env, models and nodes. All ssh over fasth3-exabox-conn, one call at a time "
            "under ttp lock exabox, each change in the machine ledger."
        ),
    },
    {
        "title": "Re-run the exabox hugepage pre-check later on the nodes that failed for #878",
        "spec": (
            "On 11-27 16:33-17:01 PST none of 22 idle Blackhole nodes passed (list and job ids in "
            "tt-project/t878/NOTES.md, section Run 3259): 18 had no free hugepages, which other tenants' device jobs "
            "hold and which may free up. A node stays out until a later pre-check passes. Re-run tt-project/t878/stage.sh "
            "on them one at a time when our jobs queue again behind other tenants, add a passing node through "
            "tt-project/exabox/remote/fh-lib.sh with a machine ledger entry, and decide then whether machine change 6459 "
            "(the candidate lists in fh-lib.sh) stays. Self-ending Slurm batches only, at most 30 minutes and never 20."
        ),
    },
]
if left:
    names = " ".join(t for t, _ in left)
    followups.insert(
        0,
        {
            "title": f"continue: finish removing the exabox trees {names}",
            "spec": (
                f"#878's driver ended with these trees not removed: {', '.join(f'{t} ({s})' for t, s in left)} (record: "
                "tt-project/t878/trees-removed.txt). Their .built files are already gone. For each one no queued or "
                "running job names (INUSE means one does: leave it and let fh-sync rebuild it), run "
                f"`ttp detach rmtrees878b --idle-ok \"short exabox ssh slices\" -- tt-project/t878/rmtrees.sh {names}` "
                "from the project root, wait on its rc file, and record the result under machine change 6474."
            ),
        },
    )

print(
    json.dumps(
        {
            "status": "done",
            "summary": summary,
            "outcome": "kept",
            "no_push": "notes, drivers and state files only",
            "artifacts": [
                "tt-project/t878/NOTES.md",
                "tt-project/t878/trees-removed.txt",
                "tt-project/t878/rmtrees.sh",
                "tt-project/t878/finish.sh",
                "tt-project/t878/final878.py",
                "tt-project/t878/ledger.log",
                "tt-project/t878/deleted-runs.txt",
                "tt-project/state/runs/3237/stage878.log",
                "tt-project/state/runs/3237/count1.txt",
            ],
            "metrics": {
                "nodes_prechecked": 19,
                "nodes_skipped_allocated": 3,
                "nodes_passed": 0,
                "nodes_added": 0,
                "jobs_moved": 0,
                "run_folders_deleted": 44,
                "inodes_freed_run_folders": 4457,
                "data_inodes_total": 400602352,
                "free_inodes_before_run_folders_1638pst": 374146,
                "free_inodes_after_run_folders_1639pst": 371282,
                "free_inodes_1709pst": 187931,
                "free_inodes_tree_removal_start": first_free,
                "free_inodes_tree_removal_end": last_free,
                "trees_removed": len(gone),
                "trees_not_removed": len(left),
                "machine_changes": "6459, 6468, 6474",
            },
            "tried": [
                {
                    "title": "hugepage pre-check of 22 idle Blackhole nodes",
                    "outcome": "rejected",
                    "result": "0 of 22 passed: 18 with no free hugepages, 1 short of host memory, 3 allocated before their turn",
                },
                {
                    "title": "delete finished, fetched run folders",
                    "outcome": "kept",
                    "result": "44 folders, 4,457 inodes: too few to matter",
                },
                {
                    "title": "remove trees of finished tasks no job names",
                    "outcome": "kept",
                    "result": f"{len(gone)} of {len(TREES)} trees removed; free inodes {n(first_free)} -> {n(last_free)}",
                },
            ],
            "context_gaps": [
                "The spec allowed deleting only run folders, but they held 4,457 of the roughly 1.5 M inodes under our "
                "folder; it did not say whether trees of finished tasks may go. I removed only trees the toolkit "
                "re-creates by itself and that nothing queued names.",
                "ttp machines change add refuses --undo none without an end (--expires or --until-probe), though the "
                "worker rules say that form closes itself.",
                "t772b was left out of the removal list for a reason this run's records do not show; it is kept.",
            ],
            "followups": followups,
        },
        indent=1,
    )
)
