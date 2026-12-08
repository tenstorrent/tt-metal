#!/bin/bash
# t1488: on_pass_cmd of the push wait (push-probe1488.sh passed). Read-only on the repository; it starts no push.
# The cell landed: the landed note and the note to sulphur (each once), obligation o569.
# Exit 10: the 10 s cell is landed and told; a worker run runs land1488.sh for the 15 s cell.
# Exit 0: the 15 s cell is landed and told; the done hand-off is written to $TTP_RESULT.
# Exit 3: a standard-tier run must judge (the push did not land, or product code under the landed commit differs from
#         the device-tested head: one 600 s preemptable blx04 job on it, never 1200, then the note to sulphur).
# Exit 4: a note was refused. 6: not run as an on_pass_cmd.
set -o pipefail
P=/home/smarton/fasth3/tt-metal; D=$P/tt-project/t1488; S=/home/smarton/fasth3/data/t1488/land
TTP=$P/tt-project/harness/bin/ttp; URL=https://github.com/tenstorrent/tt-metal/commit
PROD=(. ':(exclude)tt-project' ':(exclude,glob)**/tests/**' ':(exclude,glob)**/test_*.py' ':(exclude,glob)**/*.md'
      ':(exclude)scratch' ':(exclude)tmp')
SKIPLINE="commits made with SKIP=check-models-do-not-import-tests (it fails on the base in models/tt_dit/tools/diffvae_bench.py:756, not ours)"
[ -n "$TTP_RESULT" ] || { echo "no \$TTP_RESULT: this runs as the wait's on_pass_cmd"; exit 6; }
case "$TTP_RESULT" in $P/tt-project/state/runs/*/*) ;; *) echo "\$TTP_RESULT is outside the project's run folder"; exit 6;; esac
if [ -s $S/landed-15s.sha ]; then st=done
elif [ -s $S/landed-10s.sha ]; then st=15s; TEST=59c3debd2a7dbb6e6e3137a5be85a105c220bf7e
else st=10s; TEST=bd5a77207f8c1aa422ae811775745e3a4fe2307e; fi
# chain1488e.sh's gate: the land head whose own blx04 job was byte-identical with the first tested head's clips.
ROW=; if [ $st != done ] && [ -s $S/tested-$st.sha ]; then TEST=$(cat $S/tested-$st.sha); ROW=$(cat $S/row-$st.txt 2>/dev/null); fi
if [ $st != done ]; then
  M=$S/push-$st.marker
  if [ ! -s $M ]; then
    [ $st = 15s ] && { echo "the 10 s cell is landed and told; no push of the 15 s cell yet: run land1488.sh"; exit 10; }
    echo "no push was started (no $M)"; exit 3
  fi
  $TTP push --result "$(cat $M)" --pushed; rc=$?
  [ $rc = 0 ] || { echo "the push of the $st cell did not land (ttp push --result --pushed rc $rc): read its log and judge"; exit 3; }
  sha=$(python3 - "$(cat $M)" <<'PY'
import json, sys
try:
    d = json.load(open(sys.argv[1]))
    print(d["sha"] if d.get("status") == "pushed" and d.get("target") == "origin/ltx-rt" and d.get("sha") else "")
except Exception:
    print("")
PY
)
  if [ -z "$sha" ]; then
    sha=$(cat $S/head-$st.sha 2>/dev/null)
    [ -n "$sha" ] && git -C $P merge-base --is-ancestor $sha origin/ltx-rt 2>/dev/null \
        || { echo "the push record names no landed commit and the land head is not on origin/ltx-rt"; exit 3; }
  fi
  git -C $P cat-file -e "$sha^{commit}" 2>/dev/null || { echo "the landed commit $sha is not in the repository"; exit 3; }
  same=1; git -C $P diff --quiet $TEST $sha -- "${PROD[@]}" || same=0
  if [ $same = 1 ]; then tested="product code equal to the device-tested head ${TEST:0:12}"
    [ -z "$ROW" ] || tested="$ROW; product code of the landed commit equal to that head"
  else tested="product code differs from the device-tested head ${TEST:0:12} (another landing went in under it): a 600 s blx04 job on the landed commit is owed before sulphur is told"; fi
  VBL=$(cat $D/vb-$st.txt 2>/dev/null); [ -n "$VBL" ] || VBL="VBench owed"
  if [ ! -e $S/landed-$st.noted ]; then
    if [ $st = 10s ]; then
      text="landed: $sha Flash 10 s first + last cell: its own ladder rung 77824 with the matmul block-table floor on (15.16 s a call against 16.51 s on blx04, 3 seeds; author's table 15.22 s); $VBL; off key MINIMAX_H3_AGMM_TABLE_FLOOR=0; $tested; $SKIPLINE; the gap table has no Flash row, so no gap row: $URL/$sha"
    else
      text="landed: $sha Flash 15 s first + last cell: rung 113664 (29.18 s a clip against 29.79 s on blx04, 3 seeds, 0.61 s; author's table 27.77 s); taken by the coordinator's word with one miss told: luma at frame 120 +1.80 grey levels against a dense spread of 0.63; held frames and fur at frame 120 inside the spread; background kept 0.758 / 0.759 / 0.759 both sides; $VBL; off key MINIMAX_H3_AGMM_TABLE_FLOOR=0; $tested; $SKIPLINE: $URL/$sha"
    fi
    $TTP note "$text" || { echo "the landed note was refused"; exit 4; }
    touch $S/landed-$st.noted
  fi
  [ $same = 1 ] || { echo "the $st cell landed as $sha, but its product code differs from the device-tested head ${TEST:0:12}:"
                     git -C $P diff --stat $TEST $sha -- "${PROD[@]}" | tail -6
                     echo "one 600 s preemptable blx04 job on $sha (never 1200), then the note to sulphur"; exit 3; }
  if [ ! -e $S/sulphur-$st.noted ]; then
    LR=; [ -z "$ROW" ] || LR="The cell was ${ROW}."
    text=$(LR="$LR" python3 -c 'import os, sys; t = sys.stdin.read().replace("<SHA>", sys.argv[1]); lr = os.environ["LR"]; print(t.replace("<LANDROW>\n\n", lr + "\n\n" if lr else ""), end="")' "$sha" < $D/sulphur-$st.txt) || exit 4
    case "$text" in *"<LANDROW>"*|*"<SHA>"*) echo "a placeholder is left in the note to sulphur"; exit 4;; esac
    [ ${#text} -le 4000 ] || { echo "the note to sulphur is over 4,000 characters"; exit 4; }
    $TTP note --to sulphur "$text" > $S/sulphur-$st.out 2>&1 || { echo "the note to sulphur was refused:"; tail -5 $S/sulphur-$st.out; exit 4; }
    touch $S/sulphur-$st.noted
  fi
  if [ $st = 10s ]; then
    $TTP obligation --task 1488 progress o569 "Flash 10 s first + last cell landed on ltx-rt as $URL/$sha (15.16 s a call against 16.51 s, author's table 15.22 s); sulphur told; the 15 s cell is next" \
        || echo "obligation progress was refused (not fatal)"
    echo $sha > $S/landed-10s.sha.new && mv $S/landed-10s.sha.new $S/landed-10s.sha
    echo "the 10 s cell is landed ($sha) and told: a worker run runs land1488.sh for the 15 s cell"; exit 10
  fi
  $TTP obligation --task 1488 receipt o569 "Flash table-floor cells on ltx-rt: 10 s first + last $URL/$(cat $S/landed-10s.sha) (15.16 s against the author's 15.22 s) and 15 s first + last $URL/$sha (29.18 s against the author's 27.77 s, 1.41 s open, luma miss told); sulphur told of each; $(cat $D/vb-receipt.txt 2>/dev/null || echo 'VBench rows owed')" \
      || echo "obligation receipt was refused (not fatal)"
  $TTP obligation --task 1488 receipt o600 "Flash 15 s first + last floor cell on ltx-rt as $URL/$sha (ttp push; ${ROW:-device-tested head ${TEST:0:12}}); landed note and note to sulphur out" \
      || echo "obligation receipt o600 was refused (not fatal)"
  echo $sha > $S/landed-15s.sha.new && mv $S/landed-15s.sha.new $S/landed-15s.sha
fi
S10=$(cat $S/landed-10s.sha) S15=$(cat $S/landed-15s.sha) python3 - <<'PY' || exit 6
import json, os
s10, s15 = os.environ["S10"], os.environ["S15"]
url = "https://github.com/tenstorrent/tt-metal/commit/"
vb_owed = not os.path.exists("/home/smarton/fasth3/data/t1488/READVB")
d = "/home/smarton/fasth3/tt-metal/tt-project/t1488"
vbmsg = open(d + "/vb-msg.txt").read().strip() + " " if os.path.exists(d + "/vb-msg.txt") and not vb_owed else ""
msg = (f"Both Flash first + last cells are on ltx-rt, each as its own landing, and sulphur is told of each. "
       f"10 s: {url}{s10}, 15.16 s a call against 16.51 s on blx04 (the author's table says 15.22 s). "
       f"15 s: {url}{s15}, 29.18 s a clip against 29.79 s (the author's table says 27.77 s, so 1.41 s is still open); "
       "it went on with its missed lines told: luma at frame 120 reads +1.80 grey levels where two dense arms differ "
       "by 0.63. Off key for both: MINIMAX_H3_AGMM_TABLE_FLOOR=0. "
       + ("VBench rows for both cells are still owed: no scoring host has answered. " if vb_owed else vbmsg)
       + "Against the 10 s clip targets the Flash call is about 7.2 s over 8.0 s and 11.5 s over 3.7 s; the open cut "
       "is the attention share that task #1491 is splitting.")
check = ("after1488.sh checked for each cell: the push record says pushed to origin/ltx-rt, product code under the "
         "landed commit equals the device-tested head, the landed note and the note to sulphur were accepted. "
         "Earlier runs: the new CPU tests fail on the base (`W=/home/smarton/fasth3/data/t1488/wt-base tmp/pt.sh "
         "<test file>`: TypeError on the floor argument, AttributeError _table_floor_rungs, assert 82688 == 77824, "
         "5 failed) and pass on the heads; the review's lean lane (opus) said ship on both heads after its two "
         "blocking findings were fixed in bd5a77207f8c (the rung only for requests with both keyframes; nothing on "
         "a Wormhole mesh); review task #1515 passed the six commits. Each land head had its own 600 s preemptable "
         "blx04 job (147, then 152 and 158), never 1200. Not verified: whether the notes to sulphur left the queue.")
fol = [{"title": "Flash table floor: no floor blocking on the unpadded path, and a wiring test",
        "kind": "code",
        "spec": ("Two notes of task 1488's independent review, neither blocks serving: (1) in "
                 "models/tt_dit/pipelines/minimax_h3/pipeline_minimax_h3_flash.py `_table_floor_rungs` should also "
                 "return () when `not self.bucket_denoise` (legacy unpadded path, not served: a text-only or "
                 "start-picture request that rounds to exactly 77824 or 113664 tokens would take the floor blocking, "
                 "never measured); (2) add a CPU test that `_denoise` passes `keyframe_anchors` to `_vsa_geometry` / "
                 "`_select_bucket` and passes `agmm_table_floor_rows` through. CPU tests only, no device job.")}]
if vb_owed:
    fol.append({"title": "continue: VBench rows of the two Flash table-floor cells (task 1488)",
                "spec": ("Owed to the user and sulphur. 12 rows in /home/smarton/fasth3/data/t1488/vb/list.txt, "
                         f"waiter {d}/vbwait1488.sh (scores only through tt-project/harness/bin/fasth3-score, never "
                         "on blx04). When /home/smarton/fasth3/data/t1488/vb/*.fast.log hold the VB lines: post the "
                         "rows (with / without the rung, 10 s and 15 s, 3 seeds) as a note and to sulphur, then "
                         "`touch /home/smarton/fasth3/data/t1488/READVB`.")})
r = {"status": "done", "outcome": "landed", "no_push": "both cells reached ltx-rt through this task's own ttp push "
     f"from its land branches: {s10} (10 s) and {s15} (15 s)",
     "summary": (f"Both Flash first + last table-floor cells are on ltx-rt, each landed alone: 10 s as {s10} "
                 f"(15.16 s a call against 16.51 s; author's table 15.22 s) and 15 s as {s15} (29.18 s against "
                 "29.79 s; author's table 27.77 s; luma at frame 120 +1.80 grey levels against a dense spread of "
                 "0.63, told). Product code under each landed commit equals its device-tested head. A landed note "
                 "and a note to sulphur went out for each; obligation o569 has its receipt. "
                 + ("VBench rows are still owed (no scoring host answered): a follow-up." if vb_owed else vbmsg.strip())
                 + " gap: Flash 10 s first + last 15.16 s a call (15.23 s on the landed head, blx04 job 147) against "
                 "the author's 15.22 s dense and against 8.0 s: about 7.2 s left (11.5 s to 3.7 s); 15 s first + last "
                 "29.18 s against the author's 27.77 s: 1.41 s open; the open cuts are only what task #1491's forward "
                 "split ranks, this task adds none. reconcile: no profile bucket is reported; the floor's A/B is this "
                 "task's own pair (-1.35 s a call at 10 s, -0.61 s at 15 s, same noise, 3 seeds). conclusion: on "
                 "ltx-rt the floor runs for Flash 10 s first + last and 15 s first + last only; 5 s first keyframe "
                 "(pulse line missed) and 5 s from text (no gain, background ratio 1.113) stay out; every other "
                 "model's cells are byte-identical (the 8-step HyperFlow and LightX2V clips of the device jobs)."),
     "cells": {"cell-list": "done (earlier run)", "rule-addendum": "done (earlier runs, addenda 1-3, never rewritten)",
               "floor-10s-first-last": f"landed as {s10}",
               "floor-5s-first-keyframe": "no commit: 0.26 s a clip gained but the pulse line missed on task 1474's rows",
               "floor-15s-text": "no commit: 1.45 s a call on task 1474's rows with the picture held, but rung 111616 "
                                 "is shared with 15 s first keyframe, which misses flicker: a continue follow-up",
               "floor-15s": f"landed as {s15}; luma at frame 120 and VBench imaging quality missed, both told",
               "unchanged-cells": "held: the land heads' clips are byte-identical with the first tested heads'",
               "checks": "passed in each push (4 checks on yyz2-d26u02)",
               "push": "each cell alone with ttp push", "sulphur-note": "one per landed commit"},
     "message": msg, "self_check": check,
     "artifacts": [url + s10, url + s15, d + "/sulphur-10s.txt", d + "/sulphur-15s.txt"],
     "metrics": {"flash_10s_fl_s": 15.16, "flash_10s_fl_base_s": 16.51, "flash_15s_fl_s": 29.18,
                 "flash_15s_fl_base_s": 29.79},
     "followups": fol}
out = os.environ["TTP_RESULT"]
json.dump(r, open(out + ".tmp", "w"), indent=1); os.replace(out + ".tmp", out)
PY
echo "both cells landed and told: done hand-off written"; exit 0
