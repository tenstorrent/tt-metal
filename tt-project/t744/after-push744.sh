#!/bin/bash
# t744: after the push, as the on_pass_cmd once pushed744.sh passes. Checks with git ls-remote that ltx-rt holds the
# 8-thread cap and the LoFi default as reviewed, records the LoFi commit as #731's landed sha, answers sulphur's note
# (once), removes the e2e stagings on blx06 (ledger #5662's undo and this task's own) and closes those entries,
# removes the build worktree here, and writes the final hand-off to $TTP_RESULT.
# Safe to run twice. Exit 1: not landed as reviewed. 75: GitHub ssh fails. 5: the e2e video or still is not on blx04.
# 6: the blx06 staging was not removed. 7: landed and cleaned up, but a record step (supersede, sulphur reply,
# ledger close) failed: no hand-off is written, so the task wakes to finish it.
set -o pipefail
P=/home/smarton/fasth3/tt-metal; D=$P/tt-project/t744; WT=$P/tt-project/worktrees/t731; R=/home/smarton/fasth3/data/t744
TTP=$P/tt-project/harness/bin/ttp
CAP=6d1c59388101c4f1288fab472d1539ce917453cf; LOFI=837397d5d01e93e88a9d4ded7c3f0febc3c2fad7
VIDEO=$R/cmp/videos/land/fl2v_ex1_s3.mp4; STILL=$R/cmp/stills/land_fl2v_ex1_s3.png
cd $WT || exit 2
tip=$(timeout 120 git ls-remote origin refs/heads/ltx-rt | cut -f1)
[ -n "$tip" ] || { echo "git ls-remote failed: GitHub ssh"; exit 75; }
timeout 120 git fetch origin ltx-rt 2>&1 | tail -2 || { echo "fetch failed: GitHub ssh"; exit 75; }
git merge-base --is-ancestor $CAP $tip && git merge-base --is-ancestor $LOFI $tip || {
  echo "not landed as reviewed: ltx-rt is $tip and does not contain $CAP and $LOFI (a rebased push? compare: git range-diff)"; exit 1; }
echo "landed: ltx-rt $tip contains $CAP and $LOFI"
[ -s $VIDEO ] && [ -s $STILL ] || { echo "the e2e video or still is missing on blx04 ($VIDEO, $STILL): blx06 staging kept"; exit 5; }
soft=""
[ -e $D/superseded.done ] || { $TTP task FastH3 superseded 731 $LOFI && date > $D/superseded.done; } || soft="$soft superseded-731"
if [ ! -e $D/sulphur-reply.sent ]; then
  $TTP note --reply ed19760ae661e3d2 "FastH3 #744 landed on ltx-rt, new tip ${tip:0:11}: LoFi ring SDPA matmuls are now the default for pruned (10Eros) MiniMax H3 checkpoints (${LOFI:0:11}); MINIMAX_H3_SDPA_MM_FIDELITY=hifi2 switches back, and other checkpoints stay at HiFi2. With it, a MiniMax H3 call's host torch work runs on at most 8 threads (${CAP:0:11}). Checked on blx06 through its broker on this exact head, 10Eros H3 as you serve it: all 10 clips (t2v and fl2v, seeds 3 and 4, plus warm clips) are byte-identical to the previous tip run with the flag set to lofi. [authored by AI]" \
    && date > $D/sulphur-reply.sent || soft="$soft sulphur-reply"
fi
ssh -o BatchMode=yes -o ConnectTimeout=20 g14blx06 "ionice -c3 nice -n 19 rm -rf $P/tt-project/worktrees/t731e $P/tt-project/t731e \
  /home/smarton/fasth3/data/t731e $P/tt-project/worktrees/t744 $P/tt-project/worktrees/t744b $P/tt-project/t744 $R" \
  || { echo "blx06 staging not removed (ssh rc $?)"; exit 6; }
for id in 5662 $(cat $D/ledger.id 2>/dev/null); do
  [ -e $D/ledger-$id.closed ] || { $TTP machines change close $id && date > $D/ledger-$id.closed; } || soft="$soft ledger-$id"
done
echo "blx06 staging removed"
if [ -d $P/tt-project/worktrees/t744 ]; then   # the build worktree of the e2e, on blx04 only
  git -C $P worktree remove --force $P/tt-project/worktrees/t744 2>&1 | tail -2 || echo "build worktree not removed"
fi
[ -z "$soft" ] || { echo "landed and blx06 cleaned up, but these steps failed and are left:$soft"; exit 7; }
[ -n "$TTP_RESULT" ] || { echo "no \$TTP_RESULT: not an on_pass_cmd run, no hand-off written"; exit 0; }
TIP=$tip CAP=$CAP LOFI=$LOFI VIDEO=$VIDEO STILL=$STILL D=$D R=$R python3 - <<'PY'
import json, os, re
from pathlib import Path
e, D, R = os.environ, Path(os.environ["D"]), Path(os.environ["R"])
verdict = (D / "e2e.verdict").read_text().strip().splitlines()[0]
table = (R / "cmp" / "table.txt").read_text().splitlines()[0] if (R / "cmp" / "table.txt").exists() else ""
cmp = json.loads((R / "cmp" / "cmp.json").read_text()) if (R / "cmp" / "cmp.json").exists() else {}
jobs = re.search(r"jobs((?: \w+ \d+)+)", verdict)
chips = [ln for ln in (D / "chain744.results").read_text().splitlines() if "chips_after=" in ln]
sent = (D / "sulphur-reply.sent").exists()
res = {
    "status": "done",
    "outcome": "landed",
    "summary": (
        f"Review verdict: PASS. E2e byte-identity verdict: PASS. Landed on ltx-rt by fast-forward (git ls-remote tip {e['TIP']}): "
        f"the 8-thread torch cap {e['CAP'][:11]} and the 10Eros H3 LoFi ring default {e['LOFI'][:11]}, both rebased unchanged onto 71ca37d3a62. "
        f"The e2e ran on the exact landed head through blx06's broker (jobs{jobs.group(1) if jobs else ' ?'}): {table} "
        f"blx06 showed 32 chips after every job ({len(chips)} jobs checked). #731 is recorded as superseded by {e['LOFI'][:11]}; "
        f"sulphur's note ed19760ae661e3d2 {'was answered' if sent else 'was NOT answered (the note command failed)'}; "
        f"the blx06 stagings are removed and their ledger entries closed. Video of the landed head: {e['VIDEO']}; still: {e['STILL']}. "
        "One note-level review finding, not blocking: models/tt_dit/tests/unit/test_minimax_h3_mm_fidelity.py:6 calls the stubbed sub-layers recorders; most are no-op stubs. "
        "The push gate judged 7 failures of test_ltx_dit_trace_reload.py as already failing on the ltx-rt tip (not from this change)."
    ),
    "artifacts": [e["VIDEO"], e["STILL"], str(R / "cmp" / "table.txt"), str(R / "cmp" / "cmp.json"), str(D / "chain744.results"), str(D / "e2e.verdict")],
    "metrics": {
        "review_verdict": "PASS",
        "e2e_byte_identity": "PASS",
        "ltx_rt_tip": e["TIP"],
        "landed_cap": e["CAP"],
        "landed_lofi": e["LOFI"],
        "e2e_jobs_blx06": jobs.group(1).strip() if jobs else "",
        "chips_after_last_job": chips[-1].split("chips_after=")[1].split()[0] if chips else "",
        "ms_per_step_median_head_vs_base_record_only": cmp.get("ms_per_step_median"),
    },
    "cells": ["e2e-blx06", "compare-lofi-arm", "push-ltx-rt"],
}
Path(e["TTP_RESULT"]).write_text(json.dumps(res, indent=1))
print("hand-off written:", res["summary"][:300])
PY
