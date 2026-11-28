#!/usr/bin/env python3
"""t871: the wait's on_pass_cmd once chain871b ended (blx04, the row-max cut's second device round).

Judges /home/smarton/fasth3/data/t871/ab2: test_row_max_growth[pooled|kept_only] passed with the cut (c2) and
without it (c1) with the same output md5 per id, and the 15 ids of ids871.txt passed on c2. On a pass it brings
worktree t871 onto origin/ltx-rt if that moved (the sdpa files must stay those of 9d0f210cb20; checks rerun), and
writes the final hand-off to $TTP_RESULT. Safe to run twice.
Exit 1: a unit failed or is missing (judge871b.out says which, with the job log's tail): no hand-off, the task
wakes. Exit 7: the pass stands but the rebase or the checks failed: no hand-off, the task wakes.
"""
import datetime
import glob
import json
import os
import re
import subprocess
import sys
import zoneinfo
from pathlib import Path

P = Path("/home/smarton/fasth3/tt-metal")
D = P / "tt-project/t871"
WT = P / "tt-project/worktrees/t871"
AB = Path(os.environ.get("T871_AB", "/home/smarton/fasth3/data/t871/ab2"))
DRY = bool(os.environ.get("T871_DRY"))  # a trial of the judge: no fetch, rebase, note or receipt; the draft goes beside the results
TTP = str(P / "tt-project/harness/bin/ttp")
CUT = "9d0f210cb20"  # the device-tested row-max commit (side ref ttp/t871-rowmax-cut)
SDPA = ["ttnn/cpp/ttnn/operations/transformer/sdpa", "tests/nightly/blackhole/sdpa/test_sparse_ring_sdpa.py"]
GROWTH = ["test_row_max_growth[kept_only]", "test_row_max_growth[pooled]"]
out = []


def say(s):
    print(s)
    out.append(s)


def run(cmd, cwd=WT, timeout=120):
    try:
        r = subprocess.run(cmd, cwd=cwd, timeout=timeout, capture_output=True, text=True)
        return r.returncode, (r.stdout + r.stderr).strip()
    except subprocess.TimeoutExpired:
        return 124, f"timed out after {timeout} s"


def end(rc):
    (AB / "judge871b.out" if DRY else D / "judge871b.out").write_text("\n".join(out) + "\n")
    sys.exit(rc)


def job_tail(job):
    logs = sorted(glob.glob(f"/var/log/tt-device-broker/*_{job}.log"))
    if not logs:
        return say(f"job {job}: no broker log found")
    lines = Path(logs[-1]).read_text(errors="replace").splitlines()
    first = next((x for x in lines if re.search(r"error|Error|FAILED|Traceback|refus|\[t871\] .*(no |fail)", x)), "none")
    say(f"job {job} log {logs[-1]}: first error line: {first[:300]}")
    say("last 20 lines:\n" + "\n".join(x[:300] for x in lines[-20:]))


# 1. what ran
results = (D / "chain871b.results").read_text().splitlines() if (D / "chain871b.results").exists() else []
jobs = [m.group(1) for x in results if (m := re.search(r"job=(\d+)", x))]
done = (D / "chain871b.done").read_text().strip() if (D / "chain871b.done").exists() else "missing"
say(f"chain871b end marker: {done}; jobs: {' '.join(results) or 'none'}")

# 2. judge
bad = []
rows = {}
p = AB / "growth/growth.jsonl"
for x in p.read_text().splitlines() if p.exists() else []:
    r = json.loads(x)
    if "id" in r:
        rows[(r["arm"], r["id"])] = r  # the last row of an arm and id counts
growth = []
for i in GROWTH:
    a, b = rows.get(("c1", i)), rows.get(("c2", i))
    if not a or not b:
        bad.append(f"{i}: no row for {'c1' if not a else 'c2'}")
        continue
    for n, r in (("c1", a), ("c2", b)):
        if r.get("result") != "passed" or not r.get("finite"):
            bad.append(f"{i} on {n}: {str(r.get('result'))[:200]}")
    if a.get("md5") != b.get("md5"):
        bad.append(f"{i}: output differs with the cut (md5 {a.get('md5')} without, {b.get('md5')} with)")
    ok = a.get("result") == b.get("result") == "passed" and a.get("md5") == b.get("md5")
    growth.append(
        f"{i}: {'passed with and without the cut, outputs bit-identical' if ok else 'NOT a pass'} (md5 {b.get('md5', '')[:8]}), "
        f"pcc {b.get('pcc_ref', 0):.5f} and scale {b.get('scale', 0):.4f} against the fp64 reference"
    )
p = AB / "ids/status.txt"
st = [x.split() for x in p.read_text().splitlines() if x.strip()] if p.exists() else []
npass = sum(1 for x in st if x[-1] == "PASSED")
nores = (AB / "ids/noresult.txt").read_text().split() if (AB / "ids/noresult.txt").exists() else []
if len(st) != 15 or npass != 15 or nores:
    bad.append(
        f"ids on c2: {npass} passed of {len(st)} with a result (15 expected); not passed: "
        + ", ".join(x[0].split("::")[-1] + " " + x[-1] for x in st if x[-1] != "PASSED")
        + (f"; without a result: {' '.join(nores)}" if nores else "")
    )
for g in growth:
    say(g)
say(f"ids on c2: {npass} passed of {len(st)}")
if bad:
    say("verdict: FAIL\n" + "\n".join(bad))
    for j in jobs[-2:]:
        job_tail(j)
    if (AB / "ab871.log").exists():
        say("ab871.log tail:\n" + "\n".join((AB / "ab871.log").read_text().splitlines()[-12:]))
    end(1)
say("verdict: PASS")

# 3. the landing head: on origin/ltx-rt, the sdpa files those of the device-tested commit, checks passed
rc, o = run(["git", "status", "--porcelain"])
if rc or o:
    say(f"worktree t871 is not clean: {o[:300]}")
    end(7)
frc, fo = (1, "trial") if DRY else run(["git", "fetch", "-q", "origin", "ltx-rt"], timeout=120)
fetched = "fetched now" if frc == 0 else f"NOT fetched now (git fetch rc {frc}: {fo[-120:]}); the local ref is used"
if not DRY and run(["git", "merge-base", "--is-ancestor", "origin/ltx-rt", "HEAD"])[0] != 0:
    rc, o = run(["git", "rebase", "origin/ltx-rt"], timeout=300)
    if rc:
        run(["git", "rebase", "--abort"])
        say(f"rebase onto origin/ltx-rt failed: {o[-400:]}")
        end(7)
    rc, o = run([TTP, "checks", "--target", "origin/ltx-rt"], timeout=900)
    say("checks after the rebase: " + (o.splitlines()[-1][:300] if o else ""))
    if rc:
        end(7)
if run(["git", "diff", "--quiet", CUT, "HEAD", "--"] + SDPA)[0] != 0:
    say(f"the sdpa files of HEAD differ from {CUT}'s: not the device-tested code")
    end(7)
head = run(["git", "rev-parse", "--short=11", "HEAD"])[1]
tip = run(["git", "rev-parse", "--short=11", "origin/ltx-rt"])[1]
commits = run(["git", "log", "--reverse", "--format=%h %s", "origin/ltx-rt..HEAD"])[1].splitlines()
rc, chk = run([TTP, "checks", "--target", "origin/ltx-rt", "--dry-run"], timeout=120)
chk = next((x for x in chk.splitlines() if "check(s) passed" in x and "(recorded)" in x), "")
if not chk and not DRY:  # no recorded pass on this tree
    rc, o = run([TTP, "checks", "--target", "origin/ltx-rt"], timeout=900)
    chk = o.splitlines()[-1] if o else ""
    if rc:
        say("checks: " + chk[:300])
        end(7)
both = len(commits) == 2
say(f"head {head} on origin/ltx-rt {tip} ({fetched}); commits: {'; '.join(commits)}")
say("checks: " + chk[:300])

# 4. the hand-off
now = datetime.datetime.now(zoneinfo.ZoneInfo("America/Los_Angeles")).strftime("%H:%M PST")
jl = ", ".join(jobs) or "?"
piece = (
    f"The branch holds both cuts ({'; '.join(commits)}): #66705 was not yet on ltx-rt at {now}; if review #889 lands "
    "it first, the push's rebase drops it and the row-max cut lands alone."
    if both
    else f"#66705 is already on ltx-rt, so the branch holds the row-max cut alone ({'; '.join(commits)})."
)
table = (
    "| | ltx-rt tip | + #66705 | + row-max cut |\n|---|---|---|---|\n"
    "| op ms a call, blx04 (jobs 944, 946) | 13.171 | 11.881 | 11.726 |\n"
    "| op ms a call, exabox a06u08 (job 242396) | 13.213 | 11.892 | 11.743 |\n"
    "| ms a steady sparse step (exabox job 242420) | 1418.5 | - | 1342 |\n"
    "| 10 s Sol clip, s (same job) | 13.139 | - | 12.560 |"
)
lines = {
    "reconcile": "1.470 ms a call x 48 calls x 8 forwards = 0.565 s against 0.613 s of denoise measured (residue 0.048 s, "
    "5.9 ms a step, 8%, not assigned); whole clip -0.579 s = denoise -0.613, tail +0.028, encode +0.001, rounding 0.005.",
    "ab-check": "op rows beside #840 (13.21 / 11.78 / 11.61 ms a call on a06u08): 13.171 / 11.881 / 11.726 on blx04, 13.213 / "
    "11.892 / 11.743 on a06u08. Saving a step: #66705 62 ms (blx04) against #840's 69; row-max cut 7.4 against 8.2; "
    "fasth3-reconcile bucket rc 0 for both. All timings unprofiled (no profiler ran, so its overhead is 0 here).",
    "verdict": "first pass only, and it is exact: the before and after 10 s clips are byte-identical mp4 files (md5 "
    "b472f7f4baea51de0d7a4012a40c8427), video and audio alike, and the growth test's outputs are bit-identical with "
    "and without the cut. No VBench or audio scoring was run: there is no difference to score.",
    "target": "1342 ms a sparse step = 1.405x over dense (1886 ms); 1.55x needs 1217 ms, so 125 ms a step are left. "
    "Clip 12.56 s against NVIDIA's 3.7 s: 8.86 s left (about 7.8 s with the matmul pins already on ltx-rt, #857's "
    "1.03 s, which neither arm had).",
    "gap": "10 s clip 12.56 s against 3.7 s. These two cuts close 0.58 s measured (#66705 0.52, row-max 0.06). Open cuts "
    "(gap table): plan cache in the op up to 0.53 s (estimated, #901); member tables 0.08-0.16 s (CPU model, #904); "
    "even deal per K/V piece 0.10-0.31 s (CPU model, #905); first stage of each step up to 0.72 s (estimated, blocked "
    "on L1 space); unused K/V pieces up to 0.10 s (estimated); 13% kept about 0.79 s (estimated, quality-gated). "
    "Gap left: 8.86 s.",
    "conclusion": "both commits are fit to land: same output bit for bit, 15 of 15 device ids pass, op 13.17 -> 11.73 ms a "
    "call, clip 13.14 -> 12.56 s.",
}
review = (
    "For the review: one standard e2e on the exact landing head through blx04's broker (after `ttp occupancy blx04 "
    "--step test`, preemptable, at most 600 s), land with `ttp push`, then `tt-project/harness/bin/fasth3-gap-row "
    "pooled-cut <saved s> <landed sha> 871` (0.58 s for both cuts, 0.52 s for #66705 alone, 0.06 s for the row-max "
    "cut alone) and `ttp task FastH3 superseded 840 <landed sha>`. H3_SOL_ATTN stays off by default."
)
res = {
    "status": "done",
    "outcome": "kept",
    "summary": (
        f"The row-max cut passed its device test on blx04 (job {jl}, judged {now}) and is handed to review as its own "
        f"piece: head {head} on origin/ltx-rt {tip}. {piece} "
        f"{' '.join(growth)}; 15 of 15 nightly sparse-ring ids pass with the cut. "
        "Measured earlier: op 13.17 -> 11.88 (#66705) -> 11.73 ms a call (row-max cut) on blx04, 10 s Sol clip 13.139 "
        "-> 12.560 s with both (exabox job 242420 on bh-glx-120-a06u08), mp4 byte-identical. "
        f"{chk.split(' (recorded)')[0].split(' (full output')[0][:160]}. {review}\n"
        + "\n".join(f"{k}: {v}" for k, v in lines.items())
        + "\nself_check: ticked: the sdpa files of the head equal the device-tested commit 9d0f210cb20 (git diff empty); "
        "the device snapshots' test file and kernels have the head's md5; ttp checks 4 of 4 on the head; slop rc 0. The "
        "new test is test_row_max_growth[pooled] and [kept_only] in tests/nightly/blackhole/sdpa/test_sparse_ring_sdpa.py "
        "(a device test; run through blx04's broker by tt-project/t871/ab871b.sh). On the base commit (#66705 without the "
        "cut) it passes with the same output, as it must: the cut may change no output. Its first version (scores near "
        "+200) failed with and without the cut (blx04 job 949) and was reworked. That a missed rescale fails it is shown "
        "by the offline fp64 check (growth 287-322 raw units against the exp's range of about 228), not by a device run "
        "of a broken kernel. Ponytail lane: 1 block (offset 200 was inside the exp's range) fixed in 9d0f210cb20; 1 nit "
        "not taken (sparse_ring_streaming.hpp:711, a second rescale test that a rescaling step could skip: it would "
        "change the device-proven kernel for rare steps only)."
    ),
    "message": (
        f"Row-max cut: its device test passed on blx04 (job {jl}, checked {now}); it is handed to review for landing on ltx-rt.\n\n"
        f"{table}\n\n"
        "- Output is unchanged bit for bit: the growth test gives the same result with and without the cut, and the "
        "10 s clip is the same mp4 file before and after.\n"
        "- 15 of 15 sparse-ring device tests pass with the cut.\n"
        f"- {piece}\n"
        "- Sparse step 1342 ms = 1.405x over dense; 1.55x needs 1217 ms. Clip 12.56 s against 3.7 s (about 11.5 s "
        "with the matmul pins already on ltx-rt).\n"
        "- Nothing is live yet: the review runs one e2e on the landing head and pushes. H3_SOL_ATTN stays off by default."
    ),
    "artifacts": [
        str(AB / "growth/growth.jsonl"),
        str(AB / "ids/status.txt"),
        str(AB / "ab871.log"),
        str(D / "chain871b.results"),
        str(D / "judge871b.out"),
        str(D / "NOTES.md"),
        "/home/smarton/fasth3/data/exabox/t871-all-1128T024400/",
    ],
    "metrics": {
        "head": head,
        "ltx_rt_tip": tip,
        "blx04_jobs_round2": jl,
        "growth_ids_passed_c1_c2": "2 of 2, md5 equal",
        "nightly_ids_passed_c2": f"{npass} of 15",
        "op_ms_a_call_blx04_rt_c1_c2": "13.171 / 11.881 / 11.726",
        "op_ms_a_call_exabox_rt_c1_c2": "13.213 / 11.892 / 11.743",
        "clip_s_before_after": "13.139 / 12.560",
        "ms_a_sparse_step_before_after": "1418.5 / 1342",
    },
    "tried": [
        {"title": "main's #66705 (faster pooled-entry bias)", "outcome": "kept", "result": "13.171 -> 11.881 ms a call"},
        {"title": "row-max cut (no stored-max copy on steps that do not rescale)", "outcome": "kept",
         "result": "11.881 -> 11.726 ms a call, output bit-identical"},
    ],
}
dst = None if DRY else os.environ.get("TTP_RESULT")
draft = (AB if DRY else D) / "judge871b.result.json"
draft.write_text(json.dumps(res, indent=1) + "\n")
if dst:
    Path(dst).write_text(json.dumps(res, indent=1) + "\n")
    say(f"hand-off written to {dst}")
else:
    say(f"no $TTP_RESULT: hand-off draft in {draft}")
ev = f"t871 row-max cut device-proven on blx04 job {jl} ({now}): growth test bit-identical with and without the cut, {npass}/15 ids pass; head {head} handed to review"
if not DRY and not (D / "judge871b.noted").exists():
    run([TTP, "note", ev], cwd=P)
    run([TTP, "obligation", "progress", "o93", ev], cwd=P)
    run([TTP, "obligation", "receipt", "o93", ev], cwd=P)
    (D / "judge871b.noted").write_text(ev + "\n")
end(0)
