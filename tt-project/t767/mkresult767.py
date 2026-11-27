#!/usr/bin/env python3
# t767: write the hand-off (result.json) from the measured rows, so a wake only fills in what was still out.
# Usage: mkresult767.py waiting <epoch bound>            > $TTP_RUN_DIR/result.json
#        mkresult767.py final <six.txt> <nightly.txt>    > $TTP_RUN_DIR/result.json
#   six.txt: the 6 s table (markdown) or one line saying why it is missing; nightly.txt: one or two lines with the
#   nightly sparse counts (ns:s2nc, ns:s2f, nf:s2nc). Add "nightly_ok" as a 4th argument only when all three passed.
import json, os, sys

T = "/home/smarton/fasth3/tt-metal/tt-project/t767"
SUB = "/home/smarton/fasth3/tt-metal/tt-project/state/runs/3029/sub767c.log"
BRANCH = "ttp/t767-sparse-ring-sdpa-kernel-efficiency-user-"
HEAD = "43c58ec30684"

TABLE10 = """| mask | density | before | after | change | after / dense | after / ideal |
|---|---|---|---|---|---|---|
| dense LoFi | 1.0 | 23.49 | | | 1.00 | |
| random | 0.108 | 8.21 | 8.06 | -1.8% | 0.34 | 3.2x |
| random | 0.208 | 10.36 | 10.11 | -2.4% | 0.43 | 2.1x |
| random | 0.307 | 12.61 | 12.30 | -2.4% | 0.52 | 1.7x |
| Sol tau 1.0 (real mask) | 0.218 | 11.72 | 11.60 | -1.0% | 0.49 | 2.3x |
| Sol tau 100 (real mask) | 0.032 | 8.23 | 8.24 | 0% | 0.35 | 10.9x |
| one block per row | 0.001 | 7.27 | | | 0.31 | |
| K/V gather alone | | 3.89 | | | | |"""

MESSAGE = """Sparse attention kernel (#767): trimming the kernel gives 1-3%, not the 25% minimum, so I opened no PR. The gap to cost that follows density is a fixed 6-7 ms per call, not the per-block cost. Removing it needs a redesign of two things (below); by the cost model that is what reaches your 1.55x per step at 10 s.

**Measured, 10 s shape** (4x8, ms per call = K/V gather + attention, traced, median of 6; before and after in the same job, two rounds, blx04 job 791; ideal = density x dense):

{table10}

**6 s shape:** {six}

**Why the cost does not follow density**
- Per call at 10 s: about 6.0 ms + 21.5 ms x density. The per-block part is already close to the ideal (23.5 ms x density). The fixed part is the gap:
  - 3.9 ms: attention cannot start until the ring gather has delivered all K/V.
  - 2.3 ms: at 10 s the K/V state does not fit in a core's memory at once, so every call streams K/V twice (6 s needs one pass).
  - about 1.1 ms: start-up, plan and mask pre-pass costs.
- A mask with one block per row still costs 7.3 ms, 0.31 of dense. So the goal of 0.30 of dense at density 0.2 is out of reach on today's structure, for any mask.
- 1.55x per step at 10 s (1213 ms) needs 4.2 ms less per sparse layer call: 13.0 ms today with the mask pre-pass (Sol tau 1.0), about 8.8 needed. Even the tau 100 mask is at 9.5.

**Reconcile:** per-step x steps + stages = whole clip. Per step: 1880 ms dense - 48 sparse calls x (23.5 - 11.7 - 1.3 pre-pass) = 1376 ms, against 1414 measured in the pipeline (#764). Residue 38 ms per step, 0.8 ms per call: the pipeline's masks differ per layer and step, mine is one layer's. This task's cut is worth 6-12 ms per step, so the whole clip does not move.

**What I changed:** one kernel cut, bit-identical by design (the row max skips a copy on steps that do not rescale). Branch `{branch}`, head {head}, based on main. Independent review: no blocking finding. Nightly sparse tests: {nightly}

**What is left, largest first** (sizes from the profile's cost model, not measured):
1. One K/V pass at 10 s: about 2.3 ms per call.
2. Start attention while the gather still delivers: up to 2.5 ms per call.
3. More kept blocks per kernel step: 16% on random masks, less on Sol masks.
4. Small ones: k_chunk 512 (measured: 10% on random, 4% on Sol, output not bitwise), three others at 2-4% each.

1 and 2 together, if both deliver in full: about 1184 ms per step at 10 s (1.59x over dense). One alone: about 1300 (1.45x).

The hand-off carries a follow-up task for 1 and 2, and the ltx-rt landing spec for the small cut. I recommend landing the cut together with the redesign: alone it is worth about 6 ms per step."""

TRIED = [
    {"title": "s2nc: row max without the stored-max copy on steps that do not rescale (d149eaae9a9c)", "outcome": "kept",
     "result": "10 s, same-job A/B, two rounds: -2.4% at density 0.2, -2.4% at 0.3, -1.8% at 0.1, -1.0 to -1.3% on the Sol tau 1.0 mask, 0% on tau 100; bit-identical by design; on the branch only"},
    {"title": "kImproveRounds: fewer plan-improve rounds", "outcome": "rejected", "result": "within the spread"},
    {"title": "k_chunk 512 (caller knob)", "outcome": "shelved", "result": "-10% at rand0.2, -4% on Sol; output not bitwise"},
    {"title": "one K/V pass at 10 s", "outcome": "shelved", "result": "L1 holds 12-13 slots of 69.6 KB, one pass needs 20; worth about 2.3 ms per call; in the redesign follow-up"},
    {"title": "head-aligned static split", "outcome": "rejected", "result": "dropped (notes: Levers, with size)"},
    {"title": "token regrouping into kept blocks (#768)", "outcome": "rejected", "result": "bound about 8% on the current kernel"},
    {"title": "pipelined producer, 8-page K/V buffer, member tables during the pack wait", "outcome": "shelved",
     "result": "model 2.5%, 4% and under 1 ms; not implemented"},
    {"title": "wider steps (16 K blocks per step)", "outcome": "shelved", "result": "model -16% at rand0.2; needs a host and kernel redesign and L1 room"},
]

METRICS = {
    "dense_6s_ms": 11.843, "gather_6s_ms": 2.526, "kept_diag_6s_ms": 2.809,
    "rand0.1_6s_before_after_ms": "3.474 / 3.397", "rand0.2_6s_before_after_ms": "4.797 / 4.669",
    "rand0.3_6s_before_after_ms": "5.953 / 5.771", "sol_tau1_6s_before_after_ms": "5.461 / 5.348",
    "dense_10s_ms": 23.493, "gather_10s_ms": 3.889, "kept_diag_10s_ms": 7.266,
    "rand0.1_10s_before_after_ms": "8.213 / 8.062", "rand0.2_10s_before_after_ms": "10.363 / 10.113",
    "rand0.3_10s_before_after_ms": "12.606 / 12.301", "sol_tau1_10s_before_after_ms": "11.721 / 11.599",
    "sol_tau100_10s_before_after_ms": "8.234 / 8.244", "rand0.2_10s_ratio_dense_after": 0.430,
    "rand0.2_10s_ratio_ideal_after": 2.07, "min_required_cut_at_d02": "25%", "measured_cut_at_d02": "2.4%",
}

ARTIFACTS = [
    "/home/smarton/fasth3/data/exabox/t767-batch-1127T100356",
    "/home/smarton/fasth3/data/t767/report767.txt",
    T + "/NOTES.md",
    "/home/smarton/fasth3/data/t767/out_base_ab10_1795777842_r1/results.jsonl",
    "/home/smarton/fasth3/data/t767/out_s2nc_ab10_1795777842_r1/results.jsonl",
    "/home/smarton/fasth3/data/t767/out_base_ab10_1795777842_r2/results.jsonl",
    "/home/smarton/fasth3/data/t767/out_s2nc_ab10_1795777842_r2/results.jsonl",
    "/home/smarton/fasth3/data/t767/report767.txt",
    "branch " + BRANCH + " head " + HEAD + " (on origin/main ce7d111b5cdd)",
]

RULES = ("Rules that bind: this runs under the user #971 exception (attention and e2e speed). Device jobs only through the blx04 broker "
         "(at most 600 s, --preemptable, users first, `ttp occupancy blx04 --step test` before each) or exabox sbatch through "
         "tt-project/exabox/submit.sh (at most 2 FastH3 nodes, bh_wan_machines first, never bh_sc36_2). Never a 1200 value. Never blx06, blx01, "
         "blx03 or g15blx02. Both arms of an A/B in the same job on the same node; never re-run a finished measurement. No LTX work. "
         "No PR to main unless the user asks.")

FOLLOWUPS = [
    {"title": "Sparse ring SDPA at 10 s: remove the fixed floor (second K/V pass and the gather gate) (user #971/#975/#999)",
     "spec": (
         "Goal: on 10Eros H3's 10 s shape (9600 rows per device, 14 heads, block 64, q_chunk 64, k_chunk 256, LoFi, ring 8 on 4x8) cut "
         "`ttnn.transformer.sparse_ring_sdpa` by at least 4.2 ms per call on the Sol tau 1.0 mask (11.7 ms traced today), which is what the "
         "user's 1.55x per step needs (1414 -> 1213 ms/step; msg #999, verbatim: \"I'm pretty sure sol attention is used on hyperflow as well "
         "which is 8step.\"). User's words (verbatim, msg #971): \"optimize attention and make e2e times much faster.\" and (msg #975) "
         "\"nvidia has much bigger gains, so match nvidia or better\"; design with Fable (msg #975: \"I said fable!\"). Output identical to "
         "the current op (bitwise or PCC 1.0 on tests/nightly/blackhole/sdpa/test_sparse_ring_sdpa.py).\n"
         "Evidence (#767, do not re-measure): op time at 10 s = about 6.0 ms + 21.5 ms x density; dense 23.49; gather alone 3.89; one block "
         "per row 7.27; Sol tau 1.0 11.72; tau 100 8.23; rand0.2 10.36. The fixed part is (a) pass 1 gated by the K/V ring gather, 3.9 ms; "
         "(b) a second K/V pass because a core's L1 holds 12-13 resident slots of 69.6 KB and one pass needs 20: about 2.3 ms, producer-bound "
         "(7.7 us per piece: DRAM fetch 4.9 + multicast 2.2-3.9); (c) about 1.1 ms fixed. Notes: " + T + "/NOTES.md (sections 'Levers, with "
         "size' and 'Run 3059'); rows /home/smarton/fasth3/data/t767/out_{base,s2nc}_ab10_1795777842_r{1,2}/results.jsonl; tools in " + T +
         " (ab767.sh and exa767.sh: same-job A/B drivers; read_ab.py; rep767.py; sim767.py: stream model on a mask; reduce767.py and "
         "perdev767.py: stage tables from the profiler CSV).\n"
         "Steps: 1. Branch from `" + BRANCH + "` (head " + HEAD + ", on origin/main; it carries #767's small bit-identical cut). "
         "2. Design first, on paper and with sim767.py, and write the L1 and NoC budget of each option: (i) one pass at 10 s (a smaller "
         "resident slot, Q rows of a core spread over idle cores, or K/V kept on core between the passes so pass 2 does not fetch from DRAM "
         "again); (ii) attention starting while the gather still delivers (the producer streams K/V pieces as the ring hands them over, or "
         "the gather's senders feed the SDPA cores directly). Stop here and hand back with the numbers if neither fits. "
         "3. Implement the larger one first; same-job A/B against the branch head at 10 s and 6 s on Sol tau 1.0, Sol tau 100 and random "
         "0.1 / 0.2 / 0.3; nightly sparse tests on device; then the second. 4. Report ms per call, ratio to dense and to density x dense, "
         "and the per-step estimate with the line 'reconcile: per-step x steps + stages = whole clip, residue named'.\n"
         "Accept: identical output; nightly sparse tests pass; at least 2 ms per call less on the Sol tau 1.0 mask at 10 s is the minimum to "
         "deliver; goal 4.2 ms. Deliver: land on ltx-rt (H3 landings go there) behind one off switch, together with main's three follow-ups "
         "(cherry-picks 338f065afb66 #65585, 72f1222b6c44 #66705, 4eba1cdd9005 #66708) and #767's cut (d149eaae9a9c, 43c58ec30684), after an "
         "independent review and one H3 e2e (10Eros-Max, 10 s, Sol tau 1.0, as sulphur serves it) on the exact head. " + RULES)},
    {"title": "ltx-rt: land sparse_ring_sdpa's row-max cut with main's three follow-ups behind one off switch (from #767; fold into the redesign's landing)",
     "spec": (
         "Start this only if main's three sparse_ring_sdpa follow-ups are wanted on ltx-rt before the redesign follow-up lands: #767's cut "
         "alone is worth 1.0-1.3% of a Sol call at 10 s (about 6 ms of a 1414 ms step), and the redesign follow-up lands the same commits.\n"
         "Steps: 1. Branch from origin/ltx-rt. 2. Cherry-pick main's 338f065afb66 (#65585), 72f1222b6c44 (#66705) and 4eba1cdd9005 (#66708) "
         "in that order, then d149eaae9a9c and 43c58ec30684 from branch `" + BRANCH + "` (kernel file "
         "ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels/compute/sparse_ring_streaming.hpp); resolve against ltx-rt's copy of the "
         "op. 3. One off switch for the set (one environment variable read where the program is built, which selects ltx-rt's behaviour of "
         "today), named in the H3 serving notes. 4. CPU build; tests/nightly/blackhole/sdpa/test_sparse_ring_sdpa.py on a device, switch on "
         "and off. 5. An independent review of the diff against origin/ltx-rt. 6. One H3 e2e on the exact head (10Eros-Max, 10 s, Sol tau "
         "1.0, as sulphur serves it), base and head in the same job: output equal (md5 or PCC 1.0) and per-step time not higher; no speed "
         "gain is required. 7. Land on ltx-rt through the project's push path. Evidence for the cut: " + T + "/NOTES.md 'Run 3059'. " + RULES)},
]


def main():
    mode = sys.argv[1]
    base = {
        "no_push": "the branch is based on origin/main, not ltx-rt; the measured gain (2.4% at density 0.2) is under the spec's 25% minimum, so no PR and nothing to push; the ltx-rt landing is a separate task",
        "artifacts": ARTIFACTS, "metrics": METRICS, "tried": TRIED, "context_gaps": [],
    }
    if mode == "waiting":
        bound = int(sys.argv[2])
        r = dict(base)
        r.update({
            "status": "waiting",
            "summary": ("The before/after rows are all in. 10 s (blx04 job 791, two rounds, and exabox job 240299): the first kernel cut "
                        "(d149eaae9a9c) lowers the op by 2.4% at density 0.2 (10.36 -> 10.11 ms), 1.8% at 0.1, 2.4% at 0.3 and 1.0-1.3% on the "
                        "real Sol tau 1.0 mask. 6 s (exabox job 240607): 2.7% at density 0.2 (4.80 -> 4.67 ms, 0.39 of dense 11.84), 2.2% at 0.1, "
                        "3.1% at 0.3, 2.1% on Sol tau 1.0. Against a 25% minimum, so no PR is opened. The op at 10 s costs about 6.0 ms + 21.5 ms "
                        "x density: the fixed part (gather gate 3.9 ms, second K/V pass 2.3 ms, fixed costs 1.1 ms) is the whole gap. Review "
                        "(opus, fresh context): no block; ttp checks pass on 43c58ec30684. Still out: the nightly sparse tests on the cut. Their "
                        "three units failed in job 240607 on my job script, not on a test: the id collection printed no ids (pytest.ini's -vv "
                        "needs --collect-only -qqq, not -q; checked on CPU). I fixed job.sh in the run folder and exa767.sh, and moved the three "
                        "try markers aside, so job 240658 (queued) runs them. The finish is mechanical: final767.sh writes the final hand-off."),
            "waiting_for": "exabox run t767-batch-1127T100356: units ns:s2nc, ns:s2f, nf:s2nc (job 240658 pending on bh-glx-120-a07u08 behind other FastH3 jobs), or 05:40 PST, whichever is first",
            "wait_kind": "self",
            "retry_after_s": 1500,
            "retry_when": "bash %s/probe767.sh %s 99 || test \"$(date +%%s)\" -ge %d" % (T, SUB, bound),
            "on_pass_cmd": "bash %s/final767.sh %s %d" % (T, SUB, bound),
            "wake_tier": "standard",
            "next_step": ("Only if final767.sh exits 1 (a failed or resultless nightly test, a fail marker, or the run ended unfinished before "
                          "05:40 PST): read /home/smarton/fasth3/data/t767/final767.out and report767.txt, judge it, then write the final "
                          "hand-off with `python3 %s/mkresult767.py final /home/smarton/fasth3/data/t767/final/six.txt "
                          "/home/smarton/fasth3/data/t767/final/nightly.txt [nightly_ok]`. No resubmit, no new measurement." % T),
            "eta": "2026-11-27T05:20:00-08:00",
            "eta_basis": "job 240658 waits behind two or three queued 10 min FastH3 jobs on bh-glx-120-a07u08 (start about 04:40 PST) and runs the two subset units; the whole-file unit may need one more 10 min job behind others. Likely 05:20 PST; at 05:40 PST the finish script hands off with what is in, before 06:00 PST.",
            "cells": ["profile_10s", "op_d01", "op_d02", "op_d03"],
            "self_check": ("ttp checks: 3 of 3 passed on 43c58ec30684 (and on d149eaae9a9c before the comment fix). Ponytail lane (opus, fresh context, "
                           "spec + diff ce7d111b5cdd..d149eaae9a9c): no block finding; one fix (the second round needs a test that forces it: unit "
                           "ns:s2f, still queued); three stale comments, fixed in 43c58ec30684 (comment-only). final767.py's three exit paths "
                           "(green, unfinished, failed) checked on a made-up copy; the -qqq id listing and the status parser checked on CPU with "
                           "the repo's pytest.ini. tp-commit --check lists none of mine. Nightly sparse tests on the cut have not run yet."),
        })
    else:
        six = open(sys.argv[2]).read().strip()
        nightly = open(sys.argv[3]).read().strip()
        ok = len(sys.argv) > 4 and sys.argv[4] == "nightly_ok"
        jf = os.path.join(os.path.dirname(os.path.abspath(sys.argv[2])), "jobs.txt")
        jobs = " " + open(jf).read().strip() if os.path.exists(jf) else ""
        r = dict(base)
        r.update({
            "status": "done",
            "outcome": "shelved",
            "summary": ("The spec's minimum is not met: the one kernel cut (d149eaae9a9c, bit-identical by design) lowers the op at 10 s by 2.4% at "
                        "density 0.2 (10.36 -> 10.11 ms; same-job A/B, two rounds, blx04 job 791) against a 25% minimum, so no PR was opened and "
                        "the cut stays on the branch (head 43c58ec30684). The op costs about 6.0 ms + 21.5 ms x density at 10 s (dense 23.49): "
                        "the per-block part is near the ideal; the fixed part (gather gate 3.9 ms, second K/V pass 2.3 ms, fixed costs 1.1 ms) "
                        "is the whole gap, and a one-block-per-row mask already costs 0.31 of dense. Nightly sparse tests: " + nightly + " "
                        "6 s: " + six.splitlines()[0][:200] + " Two follow-ups carry the redesign (one K/V pass at 10 s and a gather that does "
                        "not gate pass 1; model: about 1184 ms per step, 1.59x, if both deliver) and the ltx-rt landing spec." + jobs),
            "message": MESSAGE.format(table10=TABLE10, six=six, nightly=nightly, branch=BRANCH, head=HEAD),
            "cells": ["profile_10s", "op_d01", "op_d02", "op_d03"] + (["nightly_sparse"] if ok else []),
            "self_check": ("ttp checks: 3 of 3 passed on 43c58ec30684. Ponytail lane (opus, fresh context, spec + diff ce7d111b5cdd..d149eaae9a9c): "
                           "no block finding; one fix (a test that forces the second round: unit ns:s2f; " + nightly + "); three stale comments, "
                           "fixed in 43c58ec30684 (comment-only). tp-commit --check lists none of mine. No PR: the 25% minimum is not met."),
            "followups": FOLLOWUPS,
        })
    json.dump(r, sys.stdout, indent=1)
    sys.stdout.write("\n")


main()
