#!/bin/bash
# final1463.sh: the model-free end of task 1463 (on_pass_cmd), after its last blx04 job (device test case and swap W2
# on land head 5335e68f5e7e) and the post step. It writes the done hand-off to $TTP_RESULT only when the chain and the
# post step ended 0, the device test passed, W2's state checks are ok and clip F3 is identical to F1. Anything else:
# exit 3 with the lines, which wakes a run. Reads rows only; safe to run twice.
set -o pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; D=$P/t1463; Q=/home/smarton/fasth3/data/t1463; S=$Q/post2/summary.txt
RUN=$P/state/runs/5420
[ -n "$TTP_RESULT" ] || { echo "final1463: no TTP_RESULT"; exit 4; }
crc=$(cat $D/c1463b.done 2>/dev/null || echo none); prc=$(cat $RUN/after1463c.rc 2>/dev/null || echo none)
head=$(grep -a '^t1463 jobs 2' $S 2>/dev/null | head -1)
w2=$(grep -a '^W2 single-file model' $S 2>/dev/null | tail -1); f3=$(grep -a '^W2 F3-vs-F1' $S 2>/dev/null | tail -1)
dt=$(grep -a '^device test:' $S 2>/dev/null | tail -1)
jid=$(awk -F'\t' '$2 == "end" { id = $3 } END { print id }' $D/c1463b.state 2>/dev/null)
bad=
[ "$crc" = 0 ] || bad="$bad chain rc $crc;"
[ "$prc" = 0 ] || bad="$bad post step rc $prc;"
echo "$head" | grep -q 'chain c1463b: rc 0;' || bad="$bad summary not of the ended chain;"
{ echo "$w2" | grep -q 'model (built and loaded only, no render): swap [0-9]* after' && echo "$w2" | grep -q '; Flash: swap [0-9]* after' \
  && ! echo "$w2" | grep -qE 'NOT ok|no check'; } || bad="$bad W2 state checks;"
{ echo "$f3" | grep -q 'identical: true (max abs difference 0,' && echo "$f3" | grep -q 'latent identical: true'; } || bad="$bad F3-vs-F1;"
echo "$dt" | grep -q '^device test: passed (' || bad="$bad device test;"
if [ -n "$bad" ]; then
  echo "final1463: not a clean pass:$bad"; echo "$head"; echo "$w2"; echo "$f3"; echo "$dt"
  tail -4 $D/c1463b.results 2>/dev/null | cut -c1-400; exit 3
fi
ck=$(timeout 30 ttp checks --result $P/state/runs/5384 2>&1 | tail -3); ckrc=$?
if [ $ckrc = 0 ]; then checks="passed (run folder tt-project/state/runs/5384)"
elif echo "$ck" | grep -qE 'waiting_slot|queued for a host-wide checks slot'; then
  checks="parked: the run in tt-project/state/runs/5384 was still waiting for a checks slot on the host; re-review task #1457 runs the push checks with its push"
else checks="not ended or not passed when this was written (run folder tt-project/state/runs/5384); re-review task #1457 runs the push checks with its push"; fi
if [ ! -e $D/final1463.noted ]; then
  ttp note "task #1463: last blx04 job $jid on head 5335e68f5e7e: $(echo "$dt" | cut -c1-200); $(echo "$w2" | cut -c1-260); $(echo "$f3" | cut -c1-120). Data folder now: $(timeout 60 du -sh $Q 2>/dev/null | cut -f1 || echo unknown). Hand-off: land head t1463-land 5335e68f5e7e to re-review task #1457; nothing pushed." > /dev/null 2>&1 || true
  ttp obligation receipt o569 "land head t1463-land 5335e68f5e7e52bb6e56464bd7038272416e010c: row Y within 0.5 grey level of the author's clip (job 748), swaps passed (jobs 748, $jid), device test passed (job $jid)" > /dev/null 2>&1 || true
  : > $D/final1463.noted
fi
JID=$jid W2=$w2 F3=$f3 DT=$dt CHECKS=$checks python3 -I - "$TTP_RESULT" <<'PY'
import json, os, sys

e = os.environ
jid, w2, f3, dt, checks = e["JID"], e["W2"], e["F3"], e["DT"].split("; log ")[0], e["CHECKS"]
sha = "5335e68f5e7e52bb6e56464bd7038272416e010c"
message = f"""Flash port: the land head is ready for the re-review. The darkening was ours and is fixed. Nothing is pushed.

What darkened it (outcome b): mixing Flash's two times on the device in float32. With the mix on the host in float64 the clip matches the author's.

Rows (blx04, 10 s, 1344x768, 6 forwards, same noise): mean luma minus the author's clip at frames 8 / 24 / 120, in grey levels:
- device mix (old head 10155687b2b4, job 716): -1.28 / -1.11 / -0.34; a second run was identical bit for bit, so it is not run-to-run spread
- host mix (job 716): 0.00 / +0.02 / +0.45
- final head (job 748): 0.00 / +0.02 / +0.45, bit-identical to job 716's host-mix clip; last frame against the last picture 34.15 dB (author 34.1 dB)
On the sheets and difference frames at frames 24 and 120 the still background (sign, shelf) has the same brightness; what differs is the edges of the moving characters.
Told first-pass miss: latent PCC 0.98867 against the author's (line 0.99).

Swaps on the final head:
- Flash to the 8-step HyperFlow (job 748): state check ok, the HyperFlow clip is bit-identical to the one rendered before the swap
- Flash again after the way back (job 748): check ok, clip bit-identical to the first Flash clip
- served single-file model to Flash (job {jid}; that model is built and loaded only, never rendered): {w2.split('): ', 1)[-1]}; {f3[3:]}
- {dt} (job {jid})

Read-back: the 8-step HyperFlow's device mix is off by 5% of a row's top value (Flash's was 24%); its effect on pictures was not measured here. LightX2V with 4 forwards has no second time embedder, so there is nothing to read back.

Speed: 16.77 s per timed clip with the host mix against 16.70 s with the device mix (job 716), beside 16.73 s from task #1456. The target for the 10 s stream clip is 8.0 s; this task changes no speed row.

Head for re-review task #1457: branch t1463-land, commit {sha} (local, not pushed) = 10155687b2b4 + 2c39be07ba8e (host float64 mix) + 5335e68f5e7e (adopt's way back and tests). 840 added lines: Flash pipeline 354, CPU tests 322, device test 111, base pipeline 45, transformer 7, one test line; Turbo loses 15. CPU tests: 46 pass, and the 8 new ones fail on the old head. Checks: {checks}.

One open point for the re-review, from reading the code: on the way back from Flash to an 8-step HyperFlow pipeline, release() does not clear the pipeline's saved time-embedder states, and Turbo attaches the second embedder to a newly built transformer only when they are cleared. The test rig cleared them by hand, so the identical HyperFlow clip above was made with that clear. A caller that only follows release() would run the HyperFlow without its second embedder. The fix is two lines in release() with a CPU test and one device swap; the head is not changed for it.

The first run of the swaps chain ended with code 2. That was the test rig (one shell line of the chain driver), not a job and not the head; it is fixed and the last job ran after it."""
result = {
    "status": "done",
    "outcome": "kept",
    "summary": (
        f"Land head t1463-land {sha} (10155687b2b4 + host float64 mix + adopt's way back) is handed to re-review task #1457; nothing pushed. "
        "Outcome (b): the on-device two-time mix darkened Flash (-1.28/-1.11/-0.34 grey levels at frames 8/24/120, two runs bit-identical, job 716); "
        "with the host float64 mix the final head is within 0.00/+0.02/+0.45 of the author's clip (job 748). Swaps: Flash to the 8-step HyperFlow and back give "
        f"bit-identical clips (job 748); single-file model to Flash and the device test case passed (job {jid}). Checks: {checks}. "
        "Open point: release() leaves _time_embedder_states set (the rig cleared it by hand); follow-up named."
    ),
    "message": message,
    "conclusion": (
        "The on-device float32 two-time mix darkens the Flash port after frame 0 (outcome b): -1.28/-1.11/-0.34 grey levels at frames 8/24/120 against the "
        "author's clip, bit-identical on a second run; the host float64 mix gives 0.00/+0.02/+0.45. The re-review gets branch t1463-land at " + sha + "."
    ),
    "no_push": f"the push to ltx-rt is re-review task 1457's; this task hands over land head t1463-land {sha} and pushes nothing",
    "cells": ["cpu-embed-compare", "readback", "m-dev", "m-dev2", "m-host", "swap-to-hyperflow", "swap-back", "device-test-case", "final-head"],
    "self_check": (
        "Ponytail lane on 5335e68f5e7e: pass, no block (tt-project/state/runs/5384/ponytail.json). The 8 new CPU tests fail on 10155687b2b4. "
        "Rows of jobs 716 and 748 read with sheets and difference frames before the numbers; the last job's lines were taken by this script from "
        "post2/summary.txt after strict matches (chain rc 0, post rc 0, device test 'passed', W2 checks ok, F3 identical to F1) and not read by a model. "
        "Not verified: the way back to HyperFlow without the rig's hand-clear of _time_embedder_states (code read only); the push checks (" + checks + ")."
    ),
    "artifacts": [
        "/home/smarton/fasth3/data/t1463/post2/summary.txt",
        "/home/smarton/fasth3/data/t1463/post2/sheets/",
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
        "added_lines": 840,
        "hyperflow8_device_mix_error_over_top": 0.0528,
        "last_job": jid,
    },
    "tried": [
        {"title": "device two-time mix (land head 10155687b2b4)", "outcome": "rejected", "result": "-1.28/-1.11/-0.34 grey levels at frames 8/24/120, bit-identical twice"},
        {"title": "host float64 two-time mix", "outcome": "kept", "result": "0.00/+0.02/+0.45 grey levels; 16.77 s per clip against 16.70 s"},
        {"title": "adopt's way back (release) with the swaps each way", "outcome": "kept", "result": "HyperFlow and Flash clips bit-identical after the swaps; the rig cleared _time_embedder_states by hand"},
    ],
    "context_gaps": [],
    "followups": [
        {
            "title": "Flash way back to the 8-step HyperFlow: release() clears the saved time-embedder states",
            "kind": "code",
            "spec": (
                "Branch t1463-land (" + sha + "). MiniMaxH3TurboPipeline._prepare_transformer (models/tt_dit/pipelines/minimax_h3/pipeline_minimax_h3_turbo.py "
                "lines 254-275) attaches the endpoint embedder (transformer.two_time) only when self._time_embedder_states is None. "
                "MiniMaxH3FlashPipeline.release (pipeline_minimax_h3_flash.py) does not clear it, so a transformer built after release() on a HyperFlow "
                "pipeline runs without its second embedder. Task 1463's rig cleared it by hand (tt-project/t1463/drive_flash1463.py, _swap about line 280 "
                "and _as_turbo about line 206). Fix: release() sets pipeline._time_embedder_states = None when the pipeline it gives back has that attribute; "
                "no change in Turbo's path. A CPU test that fails without it. Device: one blx04 job (600 s preemptable, never 1200) of the wx<k>a plan with "
                "the hand-clear removed from the rig: clip H1 must be bit-identical to H0. Then the new head goes to re-review task 1457."
            ),
        },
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
            "spec": "Ponytail's note on 5335e68f5e7e (tt-project/state/runs/5384/ponytail.json): Flash sends its time signal from the host, the device time_embedder is unused. The cut changes the converted cache and needs its own device run.",
        },
        {
            "title": "Flash as a served model option: the note to sulphur after task 1457's push",
            "spec": "After re-review task 1457 pushes the Flash head to ltx-rt: tell sulphur the commit, how the option is selected (MiniMaxH3FlashPipeline, adopt on a built pipeline, release for the way back), the swaps that passed (jobs 748 and " + jid + ") and the open point on _time_embedder_states.",
        },
    ],
}
tmp = sys.argv[1] + ".tmp"
with open(tmp, "w") as f:
    json.dump(result, f, indent=1)
os.replace(tmp, sys.argv[1])
print("final1463: done hand-off written")
PY
