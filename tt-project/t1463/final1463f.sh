#!/bin/bash
# final1463f.sh: the model-free end of task 1463 (on_pass_cmd of run 5469; final1463e.sh of run 5452 again, whose chain
# and post step died with the host reboot of 21:36 PST 12-07 before a job was submitted), after the one more blx04 job allowed after
# job 777 (chain c1463c again, job cap 2: swap W1 with no hand step in the rig; the device test arm e2e3c keeps job 777's
# verdict 'not ended in 564 s' and is not rerun) and the post step.
# It writes the hand-off to $TTP_RESULT only when the chain and the post step ended 0, the job ran tree ddc859a8060c,
# the state checks after each swap are ok, H1 is identical to H0, F2 to F1, and all four clips have the latents and
# the mp4 of job 748 on the head before the fix. The device test case is handed on as not finished (cell invalid, a
# continue: follow-up). Anything else: exit 3 with the lines, which wakes a run. Reads rows only; safe to run twice.
# T1463_DRY=1: no exit on a miss, no note: only to test the hand-off's text.
set -o pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; D=$P/t1463; Q=/home/smarton/fasth3/data/t1463; S=$Q/post3/summary.txt
RUN=$P/state/runs/5469; SHORT=ddc859a8060c
[ -n "$TTP_RESULT" ] || { echo "final1463f: no TTP_RESULT"; exit 4; }
crc=$(cat $D/c1463c.done 2>/dev/null || echo none); prc=$(cat $RUN/after1463f.rc 2>/dev/null || echo none)
row() { grep -a "$1" $S 2>/dev/null | tail -1; }
head=$(row '^t1463 job 3'); tree=$(row '^tree:'); sw=$(row '^swaps (')
w1c=$(row '^W1 way back to the 8-step HyperFlow:'); w1=$(row '^W1 H1-vs-H0:')
fc=$(row '^5.6 Flash after each adopt:'); f2=$(row '^5.6 F2-vs-F1:')
old=$(grep -a -A4 '^this head against the head before the fix' $S 2>/dev/null | tail -4)
dt=$(row '^device test:'); ends=$(row '^last run of each arm:')
jid=$(awk -F'\t' '$2 == "end" { id = $3 } END { print id }' $D/c1463c.state 2>/dev/null)
same() { echo "$1" | grep -q 'identical: true (max abs difference 0,' && echo "$1" | grep -q 'latent identical: true'; }
bad=
[ "$crc" = 0 ] || bad="$bad chain rc $crc;"
[ "$prc" = 0 ] || bad="$bad post step rc $prc;"
[ -n "$jid" ] || bad="$bad no ended job in the chain state;"
echo "$head" | grep -q 'chain c1463c: rc 0;' || bad="$bad summary not of the ended chain;"
echo "$tree" | grep -q "^tree: \['$SHORT'\];" || bad="$bad the job's tree is not $SHORT;"
{ echo "$w1c" | grep -q 'swap [0-9]* after [^:;]*-H1: ok (two_time {"gate": 0.25}, temb_from_host False)' \
  && ! echo "$w1c" | grep -qE 'NOT ok|no check'; } || bad="$bad W1 state check;"
same "$w1" || bad="$bad H1-vs-H0;"
{ [ "$(echo "$fc" | grep -o ': ok (two_time null, temb_from_host True)' | wc -l)" = 2 ] && ! echo "$fc" | grep -qE 'NOT ok|no check'; } \
  || bad="$bad Flash state checks;"
same "$f2" || bad="$bad F2-vs-F1;"
[ "$(echo "$old" | grep -c 'latent identical: true (max abs difference 0.0); mp4 sha256 [0-9a-f]* against [0-9a-f]*: same$')" = 4 ] \
  || bad="$bad a clip differs from job 748's;"
echo "$dt" | grep -q '^device test: not ended in 564 s' || bad="$bad device test line is not job 777's;"
[ "$jid" != 777 ] || bad="$bad no job after 777;"
if [ -n "$bad" ] && [ -z "$T1463_DRY" ]; then
  echo "final1463f: not a clean pass:$bad"; head -c 2600 $S 2>/dev/null
  tail -3 $D/c1463c.results 2>/dev/null | cut -c1-300; tail -3 $D/c1463c.log 2>/dev/null | cut -c1-300; exit 3
fi
ck=$(timeout 30 ttp checks --result $RUN --passed 2>&1 | tail -3); ckrc=$?
if [ $ckrc = 0 ]; then checks="passed on this head (run folder tt-project/state/runs/5469)"
elif echo "$ck" | grep -qE 'waiting_slot|checks slot|not run'; then
  checks="started for this head in run 5469 and not run yet when this was written (waiting for a checks slot; the ones started in runs 5425 and 5452 were parked on blx04's host load and ended with the run change and with the host reboot of 21:36 PST); re-review task #1457 runs the push checks with its push"
elif [ -z "$T1463_DRY" ] && timeout 30 ttp checks --result $RUN > /dev/null 2>&1; then
  checks="ended WITHOUT a pass on this head in run 5469 and were not read by a model ($(echo "$ck" | tr '\n' ' ' | cut -c1-300)); log tt-project/state/runs/5469/checks.out; the continue: follow-up reads them, and re-review task #1457 runs the push checks with its push"
else checks="started for this head in run 5469, not ended when this was written (tt-project/state/runs/5469/checks.out); re-review task #1457 runs the push checks with its push"; fi
if [ ! -e $D/final1463f.noted ] && [ -z "$T1463_DRY" ]; then
  ttp note "task #1463: blx04 job $jid on head $SHORT (after the release() fix, no hand step in the rig): $(echo "$w1c" | cut -c1-200); $(echo "$w1" | cut -c1-110); $(echo "$f2" | cut -c1-110); all four clips have job 748's latents and mp4. Device test case: not finished (job 777 was cut at 564 s in the test's cold kernel compiles; a continue: follow-up). Data folder now: $(timeout 60 du -sh $Q 2>/dev/null | cut -f1 || echo unknown). Hand-off: land head t1463-land $SHORT to re-review task #1457; nothing pushed." > /dev/null 2>&1 || true
  ttp obligation progress o569 "land head t1463-land ddc859a8060ce242068819d82414155ab47a401f: row Y within 0.5 grey level of the author's clip (job 748), swap W1 with no hand step passed on this head (job $jid), W2 on the head before the fix (job 767); device test case not finished (job 777 cut at 564 s in cold kernel compiles), handed on as a continue: follow-up" > /dev/null 2>&1 || true
  : > $D/final1463f.noted
fi
JID=$jid SW=$sw W1C=$w1c W1=$w1 FC=$fc F2=$f2 OLD=$old DT=$dt ENDS=$ends CHECKS=$checks TAIL=$D/job767-e2e-tail.txt TAIL7=$D/job777-e2e-tail.txt python3 -I - "$TTP_RESULT" <<'PY'
import json, os, sys

e = os.environ
jid, checks = e["JID"], e["CHECKS"]
sw, w1c, w1, fc, f2 = (e[k].split(": ", 1)[-1] for k in ("SW", "W1C", "W1", "FC", "F2"))
dt, ends = e["DT"].split("; log ")[0], e["ENDS"].split(": ", 1)[-1]
old = "; ".join(x.strip() for x in e["OLD"].splitlines())
try:
    tail767 = open(e["TAIL"]).read()
except OSError:
    tail767 = "missing: " + e["TAIL"]
try:
    tail777 = open(e["TAIL7"]).read()
except OSError:
    tail777 = "missing: " + e["TAIL7"]
sha = "ddc859a8060ce242068819d82414155ab47a401f"
lines_by_file = (
    "pipeline_minimax_h3_flash.py 358, test_flash_minimax_h3.py 357, test_pipeline_flash_minimax_h3.py 111, pipeline_minimax_h3.py 45 "
    "(12 removed), transformer_minimax_h3.py 7 (1 removed), test_sol_schedule_minimax_h3.py 1 (1 removed), pipeline_minimax_h3_turbo.py 0 (15 removed)"
)
message = f"""Flash port: release() now leaves nothing of Flash behind, and the swap holds with no hand step. The swap rows below are from the head after this fix. The device test case has not passed yet: its one run was cut by the job's time limit while it was still compiling kernels. Nothing is pushed.

Head for re-review task #1457: branch t1463-land, commit {sha} (local, not pushed) = 5335e68f5e7e + ddc859a8060c.

The fix (ddc859a8060c, 4 lines in release() and one CPU test): release() clears the pipeline's saved time-embedder states, so the next transformer built on an 8-step HyperFlow pipeline gets both time embedders again. The CPU test (a way back followed by a build of the 8-step model) fails without the change. CPU tests on this head: Flash file 19 pass; with the HyperFlow and transformer-switch files 53 pass, 2 skipped.

Rows of the swap job on this head (blx04 job {jid}, 600 s preemptable; the rig calls adopt and release only, no hand clear):
- swaps: {sw}
- W1, Flash to the 8-step HyperFlow by release(): {w1c}. H1 against H0 (the HyperFlow clip before any swap): {w1}
- Flash after each adopt (rule 5.6): {fc}. F2 against F1: {f2}
- the commit changes no pixels: each clip against the same clip of job 748 on the head before the fix: {old}
- {ends}

Device test case (test_flash_end_to_end[blackhole-4x8-fl2va-6fwd-10s], tree defaults): not passed and not failed; it has not run to its end on blx04 yet. blx04 job 777 ran it first on this head, and the rig cut it at 564 s (pytest rc 124) while the test's own warm-up was still compiling kernels cold: 1992 kernel compiles in its log, the audio decode warm-up at 4 of 12 lengths after 2 min 12 s (about 44 s a length). The job then had no time left for the swap and ended with the rig's exit 7 (part of the plan kept). The log has no FAILED, Traceback or exception line. The first line matching "error" is line 570, an op-label warning ("all_gather of tensor dim 0 along mesh axis 0 would interleave the shards ..."), followed by "error | Op | mesh_partition of tensor dim 3 along mesh axis 0, which already shards dim 0"; the passing swap job 748 logs the same message. Its last 20 lines are all "BuildKernels | compiled ..." lines (tt-project/t1463/job777-e2e-tail.txt). The post step's line: {dt}. The one more job the order allows after a rig failure went to the swap, which the push waits on. The compiled kernels are kept in the job cache, so a rerun starts warmer; it is the follow-up (one 600 s preemptable job per try, never longer).

W2 (served single-file model to Flash) was not run on this head: its two jobs went to the device test case and to W1. Its rows are from the head before the fix (job 767, 5335e68f5e7e; that model is built and loaded only, never rendered): state check ok, Flash after it ok, clip F3 bit-identical to F1. W2 goes through adopt(); the fix commit changes only release() and a CPU test.

Unchanged from the head before the fix (the clips above are the same clips): outcome (b), the on-device float32 two-time mix darkened Flash, and the host float64 mix matches the author's clip. Mean luma minus the author's clip at frames 8 / 24 / 120, 10 s, 1344x768, 6 forwards, same noise: device mix (old head 10155687b2b4, job 716) -1.28 / -1.11 / -0.34 grey levels, bit-identical on a second run; host mix (jobs 716 and 748) 0.00 / +0.02 / +0.45; last frame against the last picture 34.15 dB (author 34.1 dB). Told first-pass miss: latent PCC 0.98867 against the author's (line 0.99). Speed: 16.77 s per timed clip with the host mix against 16.70 s with the device mix (job 716); the target for the 10 s stream clip is 8.0 s, and this task changes no speed row.

Added lines against origin/ltx-rt 9ef37adb150f: 879. By file: {lines_by_file}.
Checks: {checks}. The commit was made with the hook check-models-do-not-import-tests skipped: it fails on models/tt_dit/tools/diffvae_bench.py line 756, a file this head does not touch, and the same on origin/ltx-rt.

Job 767's device test arm ended with a rig error, not a fault of the head: the rig asked pytest for the test id as collected with no device (NOTSET in its name), and on blx04 the id starts with blackhole. First error line: "ERROR: not found: .../test_pipeline_flash_minimax_h3.py::test_flash_end_to_end (no match in any of [<Module test_pipeline_flash_minimax_h3.py>])", after "collected 0 items". The rig now selects the test with -k; job 777 collected and started it."""
result = {
    "status": "done",
    "outcome": "kept",
    "summary": (
        f"Land head t1463-land {sha} (5335e68f5e7e + the release() fix) is handed to re-review task #1457; nothing pushed. "
        f"release() now clears the saved time-embedder states; its CPU test fails without the change. The swap rows are from the head after this fix "
        f"(blx04 job {jid}, no hand step in the rig): way back to the 8-step HyperFlow state check ok and H1 bit-identical to H0, Flash after the way back "
        f"bit-identical (F2 to F1), all four clips with the latents and mp4 of job 748 on the head before the fix, device test case passed. "
        f"W2 was not rerun on this head (job 767 on the head before the fix: ok). Outcome (b) stands. Checks: {checks}.\n"
        "why this size: the land head is a model option of its own (879 added lines; the list is in task #1456's hand-off: the Flash pipeline, its CPU "
        "tests and its device test); this task adds only the host float64 two-time mix, adopt's way back with the release() fix, and their CPU tests."
    ),
    "message": message,
    "conclusion": (
        "After the fix in ddc859a8060c, MiniMaxH3FlashPipeline.release() leaves an 8-step HyperFlow pipeline with no stale time-embedder state: on blx04 "
        f"(job {jid}) the HyperFlow clip after adopt and release alone is bit-identical to the one before any swap. The re-review gets branch t1463-land at " + sha + "."
    ),
    "no_push": f"the push to ltx-rt is re-review task 1457's; this task hands over land head t1463-land {sha} and pushes nothing",
    "cells": ["cpu-embed-compare", "readback", "m-dev", "m-dev2", "m-host", "swap-to-hyperflow", "swap-back", "device-test-case", "final-head"],
    "self_check": (
        "Ponytail lane on the exact head ddc859a8060c: pass, no block, 2 notes (tt-project/state/runs/5425/ponytail.json): the unused device time embedder "
        "(follow-up), and the device test's ref2va branches that never run (about 6 lines, left as they are). The new CPU test fails without the fix "
        "(checked twice). The summary step was dry-run on job 748's files before the job. The last job's lines were taken by this script from "
        "post3/summary.txt after strict matches (chain rc 0, post rc 0, tree ddc859a8060c, device test 'passed', state checks ok after each swap, H1 "
        "identical to H0, F2 to F1, four clips with job 748's latents and mp4 sha256) and were not read by a model. Not verified: W2 on this head "
        "(job 767 ran it on 5335e68f5e7e); traced swaps on a 4x32 mesh; server code; the push checks (" + checks + "). "
        "The code commit skipped the hook check-models-do-not-import-tests (it fails on an untouched file, the same on origin/ltx-rt)."
    ),
    "job_767_e2e_log_tail": tail767,
    "artifacts": [
        "/home/smarton/fasth3/data/t1463/post3/summary.txt",
        "/home/smarton/fasth3/data/t1463/post3/pairs.json",
        "/home/smarton/fasth3/data/t1463/out/flashw3c/wayback.json",
        "/home/smarton/fasth3/data/t1463/out/e2e3c/e2e.json",
        "/home/smarton/fasth3/data/t1463/post2/summary.txt",
        "/home/smarton/fasth3/data/t1463/post/measure.out",
        "/home/smarton/fasth3/tt-metal/tt-project/t1463/",
        "branch t1463-land " + sha,
    ],
    "metrics": {
        "luma_minus_author_f8_f24_f120_device_mix": "-1.28/-1.11/-0.34",
        "luma_minus_author_f8_f24_f120_final_head": "0.00/+0.02/+0.45",
        "last_frame_psnr_db_final_head": 34.15,
        "latent_pcc_vs_author": 0.98867,
        "seconds_per_clip_host_mix": 16.77,
        "seconds_per_clip_device_mix": 16.70,
        "added_lines": 879,
        "hyperflow8_device_mix_error_over_top": 0.0528,
        "last_job": jid,
        "h1_vs_h0_after_fix": "bit-identical",
        "f2_vs_f1_after_fix": "bit-identical",
    },
    "tried": [
        {"title": "device two-time mix (land head 10155687b2b4)", "outcome": "rejected", "result": "-1.28/-1.11/-0.34 grey levels at frames 8/24/120, bit-identical twice"},
        {"title": "host float64 two-time mix", "outcome": "kept", "result": "0.00/+0.02/+0.45 grey levels; 16.77 s per clip against 16.70 s"},
        {"title": "adopt's way back (release) with the swaps each way", "outcome": "kept", "result": "HyperFlow and Flash clips bit-identical after the swaps (jobs 748, 767)"},
        {"title": "release() clears the saved time-embedder states (ddc859a8060c)", "outcome": "kept", "result": f"job {jid}: H1 bit-identical to H0 with no hand step in the rig; the four clips equal job 748's"},
    ],
    "context_gaps": [],
    "followups": [
        {
            "title": "8-step HyperFlow: its device two-time mix is off by 5% of a row's top value; test the host float64 mix on it",
            "kind": "code",
            "spec": (
                "Task 1463's read-back (job 748, /home/smarton/fasth3/data/t1463/post2/summary.txt): on the served 8-step HyperFlow (gate 0.25) the device "
                "mix differs from host float64 by 0.0528 of a row's top value (Flash: 0.24, which darkened its clip by 1.3 grey levels). Render one same-noise "
                "pair on base H3 with HyperFlow at 8 forwards, device mix against a host float64 mix (as MiniMaxH3FlashTimeEmbedding does), and read luma "
                "and detail against the CPU reference; land the host mix if it is closer. Covered by the order on HyperFlow sharpness (user msg 3552 c)."
            ),
        },
        {
            "title": "Flash: stop building and uploading the unused device time_embedder",
            "kind": "code",
            "spec": "Ponytail's note on ddc859a8060c (tt-project/state/runs/5425/ponytail.json; transformer_minimax_h3.py about line 379): Flash sends its time signal from the host, the device time_embedder is unused. The cut changes the converted cache and needs its own device run.",
        },
        {
            "title": "Flash swap W2 (served single-file model to Flash) on the head after the release() fix",
            "spec": (
                "Only if the re-review wants it on the exact head: one blx04 job (600 s preemptable, never 1200) with task 1463's rig (tt-project/t1463/launch1463.sh, "
                "the plan of chain c1463b's second job, label wx<k>b) on ddc859a8060ce242068819d82414155ab47a401f. Job 767 passed it on 5335e68f5e7e (state check ok, "
                "F3 bit-identical to F1); the fix commit changes only release() and a CPU test, and W2 goes through adopt()."
            ),
        },
        {
            "title": "Flash as a served model option: the note to sulphur after task 1457's push",
            "spec": "After re-review task 1457 pushes the Flash head to ltx-rt: tell sulphur the commit, how the option is selected (MiniMaxH3FlashPipeline, adopt on a built pipeline, release for the way back, no other step), and the swaps that passed (jobs 748, 767 and " + jid + ").",
        },
    ],
}
dtest = (
    "invalid: not finished. blx04 job 777 ran test_flash_end_to_end[blackhole-4x8-fl2va-6fwd-10s] on this head and the rig cut it at 564 s "
    "(pytest rc 124) in the test's cold kernel compiles; no failure line in its log; not rerun (the one more job allowed went to swap W1)"
)
result["cells"] = {
    "cpu-embed-compare": "done in an earlier run of this task and reported in its hand-offs; not rerun here",
    "readback": "device mix against host float64: off by 0.24 of a row's top value on Flash, 0.0528 on the 8-step HyperFlow (job 748, post2/summary.txt)",
    "m-dev": "-1.28 / -1.11 / -0.34 grey levels against the author's clip at frames 8 / 24 / 120 (job 716)",
    "m-dev2": "second run of the device mix: bit-identical to the first (job 716)",
    "m-host": "0.00 / +0.02 / +0.45 grey levels (jobs 716 and 748); the head keeps the host float64 mix",
    "swap-to-hyperflow": f"job {jid} on the head after the fix, no hand step: {w1c}; H1 against H0: {w1}",
    "swap-back": f"job {jid}: Flash after each adopt: {fc}; F2 against F1: {f2}. W2 (served single-file model to Flash): job 767 on the head before the fix, ok",
    "device-test-case": dtest,
    "final-head": f"t1463-land {sha}, local, not pushed; 879 added lines against origin/ltx-rt 9ef37adb150f",
}
why = result["summary"][result["summary"].index("why this size:"):]
result["summary"] = (
    f"Land head t1463-land {sha} (5335e68f5e7e + the release() fix) is handed to re-review task #1457; nothing pushed. "
    f"The swap rows are from the head after this fix (blx04 job {jid}, no hand step in the rig): way back to the 8-step HyperFlow state check ok and H1 "
    "bit-identical to H0, Flash after the way back bit-identical (F2 to F1), all four clips with the latents and mp4 of job 748 on the head before the fix. "
    "Not finished: the device test case. Job 777 ran it first and the rig cut it at 564 s (pytest rc 124) while its warm-up compiled kernels cold "
    "(1992 compiles, audio decode warm-up at 4 of 12 lengths); no failure line in its log; the one more job allowed went to the swap, so its rerun is "
    f"the continue: follow-up. W2 was not rerun on this head (job 767 on the head before the fix: ok). Outcome (b) stands. Checks: {checks}.\n" + why
)
result["conclusion"] += " The device test case has not run to its end on blx04 (job 777 was cut in its cold kernel compiles); its rerun is a follow-up."
sc = result["self_check"]
assert "device test 'passed', " in sc and "Not verified: W2" in sc
result["self_check"] = sc.replace("device test 'passed', ", "").replace(
    "Not verified: W2",
    "Not verified: the device test case to its end (job 777 was cut in its warm-up; a model read that from the log, e2e.json and the chain state in run 5452); W2",
)
result["job_777_e2e_log_tail"] = tail777
result["artifacts"].append("/home/smarton/fasth3/tt-metal/tt-project/t1463/job777-e2e-tail.txt")
result["metrics"]["device_test_case"] = "not ended in 564 s (job 777, pytest rc 124, cold kernel compiles)"
result["tried"].append({"title": "device test case in one 600 s job (job 777)", "outcome": "shelved", "result": "cut at 564 s in the warm-up's cold kernel compiles (4 of 12 audio decode lengths after 2 min 12 s); the kernels are kept in the JIT cache"})
result["followups"].insert(0, {
    "title": "continue: Flash device test case (test_flash_end_to_end) on land head ddc859a8060c, with the kernels of job 777 warm",
    "spec": (
        "Task #1463 handed re-review task #1457 the land head t1463-land ddc859a8060ce242068819d82414155ab47a401f with the swap rows (blx04 job " + jid + "). "
        "Left: the tree's device test case test_flash_end_to_end[blackhole-4x8-fl2va-6fwd-10s] "
        "(models/tt_dit/tests/models/minimax_h3/test_pipeline_flash_minimax_h3.py) has not run to its end on blx04. Job 777 ran it for 564 s and was cut "
        "(pytest rc 124) while its warm-up compiled kernels cold (audio decode warm-up at 4 of 12 lengths after 2 min 12 s; log "
        "/home/smarton/fasth3/data/t1463/out/e2e3c/run.last.log, tail in tt-project/t1463/job777-e2e-tail.txt). The compiled kernels are in the rig's JIT "
        "cache (/home/smarton/fasth3/data/t1444/jit), so a rerun starts where that one stopped. Steps: with task 1463's rig (tt-project/t1463/launch1463.sh "
        "<sha> <new chain name> <label> <plan> 1; job1463.sh's label cases: add a case that runs only the e2e arm under a new arm name, since e2e3c has its "
        "arm.ok) submit one 600 s preemptable blx04 job (never 1200) that runs only the device test. If it is cut again in the warm-up, one more (the cache "
        "is warmer each time); if it still does not end, restructure (the warm-up of the audio decode lengths in a job of its own), never a longer timeout. "
        "Also read the checks of this head if they ended without a pass (ttp checks --result tt-project/state/runs/5469). Report passed, or the failing "
        "line, to re-review task #1457. No push: the push to ltx-rt is task 1457's."
    ),
})
tmp = sys.argv[1] + ".tmp"
with open(tmp, "w") as f:
    json.dump(result, f, indent=1)
os.replace(tmp, sys.argv[1])
print("final1463f: done hand-off written")
PY
