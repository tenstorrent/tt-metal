#!/bin/bash
# t932: the model-free end of the 10 s text cell (shape of t941/land941.sh). It waits for the camera rows' scoring
# job (vbcam10 of run 3579), applies gate932.py (its rule was fixed before any of those rows existed) and, only on
# GATE PASS with ltx-rt's tip still the reviewed head's parent, lands that head with `ttp push --detach`, then sends
# the landed note and the note to sulphur. Whatever the gate does not cover stops here, its reason in $L for a run.
# The look, the background row, the e2e, the host tests, `ttp checks` and the lean-code lane passed in run 3579.
# Launch from the run whose folder holds ponytail.json for the head (the push gate reads it from $TTP_RUN_DIR):
#   ttp detach --step none --idle-ok "waits on blx04's scoring places" land932 -- bash tt-project/t932/land932.sh <head>
# Exit 0: landed (LANDED line), or GATE FAIL recorded (the cell stays on full steps). 2: set-up fault.
# 3: ltx-rt moved (a run re-picks, tests, checks, runs the lane and pushes). 4: borderline rows (a run judges).
# 5: the push was refused or did not land. 6: the scoring job failed, lacks rows, or did not end in the wait.
set -o pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; D=$P/t932; W=$P/worktrees/t932; ttp=$P/harness/bin/ttp
E=/home/smarton/fasth3/data/t932/e2e/df9398148_f243; RC=$P/state/runs/3579/vbcam10.rc; L=/home/smarton/fasth3/data/t932/land932.out
H=${1:?head}; LATE=$(date -d '2026-11-29 05:30 UTC' +%s)
say() { echo "[land932] $(date '+%F %H:%M:%S %Z') $*" | tee -a $L; }
stop() { rc=$1; shift; say "STOP: $*"; exit $rc; }
say "head $H"
[ -n "$TTP_RUN_DIR" ] || stop 2 "no \$TTP_RUN_DIR: launch with ttp detach from a worker run"
grep -q "$H" "$TTP_RUN_DIR/ponytail.json" && grep -q '"verdict": "pass"' "$TTP_RUN_DIR/ponytail.json" \
  || stop 2 "$TTP_RUN_DIR/ponytail.json does not pass $H"
cd $W || stop 2 "no worktree"
[ "$(git rev-parse HEAD)" = $H ] || stop 2 "the worktree is not at $H"
[ -z "$(git status --porcelain --untracked-files=no)" ] || stop 2 "the worktree has uncommitted changes"
BASE=$(git rev-parse HEAD~1)

end=$(( $(date +%s) + 10800 )); told=
while [ ! -e $RC ]; do
  now=$(date +%s)
  [ $now -lt $end ] || stop 6 "the scoring job vbcam10 has not ended after 3 h: $(grep -l '^VB ' $E/vb/*.log 2>/dev/null | wc -l) of 10 rows"
  if [ -z "$told" ] && [ $now -ge $LATE ]; then
    told=1
    $ttp note "t932 10 s text cell: its camera VBench rows are still scoring at 21:30 PST ($(grep -l '^VB ' $E/vb/*.log 2>/dev/null | wc -l) of 10 done, blx04's 4 scoring places were full), so it cannot land by 22:00 PST; land932.sh lands it within 5 min of the last row if the rows pass, about 4 min a row from here" || say "late note failed"
  fi
  sleep 20
done
[ "$(cat $RC)" = 0 ] || stop 6 "the scoring job ended rc $(cat $RC): $(tail -3 $P/state/runs/3579/vbcam10.log | tr '\n' ' ')"

python3 -I $D/gate932.py $E/vb off default >> $L 2>&1; g=$?
G=$(grep -h '^GATE' $L | tail -1); M=$(grep -h '^MEAN' $L | tail -1); M=${M#MEAN }
say "gate rc=$g: $G"
case $g in
  0) ;;
  3) $ttp note "t932 10 s text cell fails its camera VBench row (default against full steps: $M; ${G#GATE FAIL }): 10 s text jobs stay on full steps, nothing lands" || true
     say "FAILED: the cell stays on full steps"; exit 0 ;;
  4) stop 4 "borderline rows ($M): a run looks at the clips again and judges" ;;
  *) stop 6 "rows missing: $G" ;;
esac

timeout 120 git fetch -q origin ltx-rt || stop 5 "fetch failed (GitHub ssh)"
tip=$(git rev-parse FETCH_HEAD)
if ! git merge-base --is-ancestor $H $tip; then
  [ "$tip" = $BASE ] || stop 3 "ltx-rt moved to $tip (the reviewed head sits on $BASE): re-pick, 176 host tests, ttp checks, lane, push"
  land=
  for try in 1 2; do
    out=$($ttp push --detach $land 2>&1); rc=$?
    echo "$out" | tail -8 >> $L
    m=$(echo "$out" | sed -n 's/^marker: //p' | tail -1)
    if [ $rc != 0 ] || [ -z "$m" ]; then
      [ -z "$land" ] && echo "$out" | grep -q -- '--land' && { land=--land; continue; }
      stop 5 "ttp push --detach $land rc $rc, no marker"
    fi
    echo "$m" > /home/smarton/fasth3/data/t932/land932.marker; say "push started, marker $m"
    pend=$(( $(date +%s) + 840 )); p=1
    while [ $(date +%s) -lt $pend ]; do
      $ttp push --result "$m" --pushed >> $L 2>&1; p=$?
      [ $p = 1 ] || break
      sleep 20
    done
    [ $p = 0 ] && break
    res=$($ttp push --result "$m" 2>&1 | tail -8); echo "$res" >> $L
    [ -z "$land" ] && echo "$res" | grep -q -- '--land' && { land=--land; continue; }
    stop 5 "the push did not land (probe rc $p)"
  done
  timeout 120 git fetch -q origin ltx-rt || stop 5 "fetch after the push failed"
fi
S=$(git log -40 --format=%H --fixed-strings --grep="10Eros-Max Non-Turbo text jobs reuse steps by default on 10 s clips" FETCH_HEAD | head -1)
[ -n "$S" ] || stop 5 "not landed: the commit is not on origin/ltx-rt"
say "LANDED $S"
$ttp note "landed: ${S:0:11} 10Eros-Max Non-Turbo text jobs reuse steps by default on 10 s clips: 86.47 -> 51.28 s a clip on camera prompts (21 of 49 steps reused), 86.89 -> 46.32 s on still prompts (24 of 49); camera VBench $M; off switch MINIMAX_H3_STEP_CACHE=0; live once sulphur deploys it" || say "landed note failed"
$ttp note --to sulphur "ltx-rt ${S:0:11} turns the step cache on by default for 10Eros-Max Non-Turbo ('Full steps') text jobs at 10 s (243 frames, 1344x768): where MINIMAX_H3_STEP_CACHE is unset they run it at 0.06276. Clip time on blx04: 86.47 -> 51.28 s on camera-motion prompts, 86.89 -> 46.32 s on still prompts; VBench level, background as steady as full steps. Off switch: MINIMAX_H3_STEP_CACHE=0. Nothing to set on your side: deploy ltx-rt at or after that commit. 6 s text and image jobs already have it (d67148c1091, cc5324750d4); 10 s image jobs stay on full steps (softer on 2 of 5 clips). [Authored by AI]" >> $L 2>&1 || say "sulphur note failed"
say "notes sent"
