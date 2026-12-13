#!/bin/bash
# t1754, project host side: the prompt-encode reuse on reference (ref2va) requests, shown on yyz2-d30u08 by one device
# job that renders the same clips with the reuse on and off in one process. Modeled on task 1725's tip2.sh.
#   tip1754.sh stage <commit>                      disk only, no lock: export the tree, copy it and the drivers to the box
#   tip1754.sh go <tag> <budget s> <commit> <mode> mode case or run: one hold of the box's lock, then the rows come back
#   tip1754.sh fetch <tag> <mode>                  disk only: copy the rows again (after a `go` whose copy failed)
# stage: git archive of <commit> from the task's worktree into $D/tree-<12 hex>, rsync to $Q/tree-<12 hex> with hard
#   links against task 1725's tree-3dba04a274bc, then drive1754.py and job1754.sh (made by mk1754.py into $D/u) and
#   run1754.sh; sha256 compared on both sides.
# go: `ttp occupancy`, then `ttp lock` around a body that starts run1754.sh on the box and waits for its rc file
#   (budget + 90 s at most; no reset by us). Then results.jsonl, run.log and rows.txt go to $D/out/<tag>/ and the
#   runner's exit code to $D/out/<tag>/rc (252-254: the body's own word, see below). A budget over 570 s is refused.
# Exit of go: the runner's code (0 done, 7 out of time, 75 busy, 4 chips missing, 3 a file is missing, 6 failed;
#   254 not started, 253 no rc file and the runner still runs, 252 the box did not answer); 75 without an rc file:
#   occupancy said no or the lock's body never ran; 9: the job is done but its rows could not be copied (use fetch).
set -uo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; W=$P/worktrees/t1754; HERE=$(dirname "$(readlink -f "$0")")
D=/home/smarton/fasth3/data/t1754
BOX=yyz2-d30u08; T=/mnt/raid/smarton/fasth3-d30u08; Q=$T/t1754; LINK=$T/t1725/tree-3dba04a274bc
S="ssh -o BatchMode=yes -o ConnectTimeout=12"; ME=$(readlink -f "$0")
CPU=$P/harness/bin/fasth3-cpu
say() { echo "tip1754 $(TZ=America/Los_Angeles date '+%H:%M:%S PST'): $*"; }
if [ "${1:-}" = --held ]; then  # inside the hold of the box's lock: start the runner, wait for its rc file
  TAG=$2; BUDGET=$3; C=$4; MODE=$5; t0=$(date +%s); rc=; STOPPED=0
  # a stop of this hold (urgent work wants the box) ends the body cleanly: TERM to the runner, which passes it on
  trap 'timeout 25 $S $BOX "kill -TERM \$(cat $Q/jobs/run-$TAG.pid) 2> /dev/null"; STOPPED=1' TERM HUP INT
  timeout 40 $S $BOX "test -x $Q/run1754.sh && mkdir -p $Q/jobs && rm -f $Q/jobs/run-$TAG.rc && { setsid nohup $Q/run1754.sh $TAG $BUDGET $C $MODE > $Q/jobs/run-$TAG.log 2>&1 < /dev/null & echo started; }" > $D/jobs/$TAG.start 2>&1
  if ! grep -q started $D/jobs/$TAG.start; then
    echo "tip1754: $TAG not started: $(head -n 2 $D/jobs/$TAG.start | tr '\n' ' ' | cut -c1-200)" | tee $D/jobs/$TAG.log
    echo 254 > $D/jobs/$TAG.rc; exit 254
  fi
  while [ $(date +%s) -lt $((t0 + BUDGET + 90)) ]; do
    sleep 15 & wait $!
    rc=$(timeout 25 $S $BOX "cat $Q/jobs/run-$TAG.rc 2> /dev/null" 2> /dev/null | head -n 1)
    case $rc in ''|*[!0-9]*) rc= ;; *) break ;; esac
  done
  timeout 40 $S $BOX "cat $Q/jobs/run-$TAG.log" > $D/jobs/$TAG.log 2>&1
  el=$(($(date +%s) - t0))
  if [ -z "$rc" ]; then
    alive=$(timeout 25 $S $BOX "kill -0 \$(cat $Q/jobs/run-$TAG.pid) 2> /dev/null && echo alive || echo gone" 2> /dev/null | head -n 1)
    case $alive in alive) rc=253 ;; gone) rc=6 ;; *) rc=252 ;; esac
    echo "tip1754: $TAG no rc file after $el s; the runner is ${alive:-not reachable}" >> $D/jobs/$TAG.log
  fi
  echo "tip1754: $TAG rc $rc after $el s (stop asked: $STOPPED)" >> $D/jobs/$TAG.log
  echo $el > $D/jobs/$TAG.seconds
  echo $rc > $D/jobs/$TAG.rc
  $P/harness/bin/fasth3-box-hours add $BOX 1754 $el "prompt-encode reuse on reference requests, $MODE job on ltx-rt $C (job $TAG)" > /dev/null 2>&1
  exit $rc
fi
fail() { say "FAIL $1: $2"; exit 1; }
fetch() {  # fetch <tag> <mode>: the three text files of that job's out folder, no .pt files
  local tag=$1 label=srvw4def-t1754 f=$D/out/$1/results.jsonl
  [ $2 = case ] && label=case-$tag
  mkdir -p $D/out/$tag
  timeout 200 rsync -rc --bwlimit=4000 -e "$S" --include=results.jsonl --include=run.log --include=rows.txt \
    --exclude='*' $BOX:$Q/out/$label/ $D/out/$tag/ || return 1
  # the run label's folder is one per box, not per tag: rows of another job are told, not passed off as this one's
  if [ $2 = run ] && [ -s $f ] && [ "$(grep -c . $f)" != "$(grep -c "\"job\": \"$tag\"" $f)" ]; then
    say "WARNING: $f holds rows that are not of job $tag (a later job's folder was copied)"; return 1
  fi
  return 0
}
ACT=${1:-}
case $ACT in
stage)
  A=${2:?commit}
  FULL=$(git -C $W rev-parse --verify --quiet "$A^{commit}") || { echo "no commit '$A' in $W"; exit 2; }
  C=${FULL:0:12}; E=$D/tree-$C
  [ -s $D/u/drive1754.py ] && [ -s $D/u/job1754.sh ] || { echo "no $D/u/drive1754.py or job1754.sh: run mk1754.py first"; exit 2; }
  mkdir -p $D/jobs
  if [ ! -e $E/COMMIT ]; then
    rm -rf $E.new; mkdir -p $E.new
    $CPU bash -c "set -o pipefail; git -C $W archive $C models tests tt_py_test_utils_common conftest.py pytest.ini | tar -x -C $E.new" || fail stage "export of $C failed"
    echo $C > $E.new/COMMIT; mv $E.new $E
  fi
  timeout 40 $S $BOX "mkdir -p $Q/jobs && test -e $LINK/COMMIT" || fail stage "no ssh to $BOX, or $Q could not be made, or no ${LINK##*/} in t1725 there"
  if ! timeout 40 $S $BOX "test -e $Q/tree-$C/COMMIT"; then
    timeout 60 $S $BOX "rm -rf $Q/tree-$C.new"
    timeout 280 rsync -rlc --bwlimit=4000 --rsync-path="nice -n 19 ionice -c3 rsync" -e "$S" \
      --link-dest=$LINK $E/ $BOX:$Q/tree-$C.new/ || fail stage "rsync of tree-$C failed"
    timeout 40 $S $BOX "mv $Q/tree-$C.new $Q/tree-$C" || fail stage "the tree could not be moved into place"
  fi
  timeout 90 rsync -c --bwlimit=4000 -e "$S" $HERE/run1754.sh $D/u/drive1754.py $D/u/job1754.sh $BOX:$Q/ || fail stage "rsync of the drivers failed"
  timeout 60 $S $BOX "chmod +x $Q/run1754.sh $Q/job1754.sh; cat $Q/tree-$C/COMMIT; find $Q/tree-$C -type f | wc -l; find $Q/tree-$C -type f -links 1 | wc -l; cd $Q && sha256sum drive1754.py job1754.sh run1754.sh | cut -c1-16" > $D/jobs/stage.box 2>&1
  (cd $D/u && sha256sum drive1754.py job1754.sh | cut -c1-16; sha256sum $HERE/run1754.sh | cut -c1-16) > $D/jobs/stage.here
  [ "$(tail -n 3 $D/jobs/stage.box)" = "$(cat $D/jobs/stage.here)" ] || fail stage "the drivers on the box are not the task's: $(tail -n 3 $D/jobs/stage.box | tr '\n' ' ')"
  [ "$(head -n 1 $D/jobs/stage.box)" = $C ] || fail stage "the tree's COMMIT file on the box is not $C"
  say "STAGED tree-$C: $(sed -n '1,3p' $D/jobs/stage.box | tr '\n' ' ')(COMMIT, files, files not linked; $(find $E -type f | wc -l) files here); drivers: sha256 equal here and on the box"
  ;;
go)
  TAG=${2:?tag}; BUDGET=${3:?budget in seconds}; C=${4:?commit, 12 hex}; MODE=${5:?mode: case or run}
  case $TAG in *[!a-z0-9-]*) echo "tag: a-z, 0-9 and - only"; exit 2 ;; esac
  case $BUDGET in ''|*[!0-9]*) echo "budget in seconds"; exit 2 ;; esac
  BUDGET=$((10#$BUDGET))
  [ $BUDGET -le 570 ] || { echo "REFUSED: a budget of $BUDGET s is over 570 s"; exit 2; }
  [ $BUDGET -ge 150 ] || { echo "budget 150..570 s (job1754.sh takes no less)"; exit 2; }
  [[ $C =~ ^[0-9a-f]{12,40}$ ]] || { echo "commit: 12 to 40 hex digits"; exit 2; }
  C=${C:0:12}
  case $MODE in case|run) ;; *) echo "mode: case or run"; exit 2 ;; esac
  [ -e $D/tree-$C/COMMIT ] || { echo "tree-$C is not staged from here: tip1754.sh stage $C"; exit 2; }
  [ ! -e $D/out/$TAG/rc ] || { echo "tag $TAG has run already ($D/out/$TAG/rc): take a new tag"; exit 2; }
  mkdir -p $D/jobs $D/out/$TAG
  ttp occupancy $BOX --step test > $D/jobs/occupancy-$TAG.out 2>&1; orc=$?
  [ $orc = 0 ] || { say "occupancy rc $orc: $(tail -n 1 $D/jobs/occupancy-$TAG.out | cut -c1-160); nothing sent"; exit 75; }
  rm -f $D/jobs/$TAG.rc
  ttp lock --timeout 900 $BOX -- bash $ME --held $TAG $BUDGET $C $MODE > $D/jobs/send-$TAG.out 2>&1; lrc=$?
  rc=$(head -n 1 $D/jobs/$TAG.rc 2> /dev/null)
  case $rc in ''|*[!0-9]*) say "lock rc $lrc and no rc of the body: it never ran or was cut off: $(tail -n 1 $D/jobs/send-$TAG.out | cut -c1-200)"; exit 75 ;; esac
  echo $rc > $D/out/$TAG/rc
  say "$TAG ($MODE, tree $C): rc $rc after $(cat $D/jobs/$TAG.seconds 2> /dev/null) s: $(tail -n 1 $D/jobs/$TAG.log 2> /dev/null | cut -c1-200)"
  case $rc in 254|252) exit $rc ;; esac
  if ! fetch $TAG $MODE; then
    say "the rows of $TAG could not be copied back: tip1754.sh fetch $TAG $MODE"; [ $rc != 0 ] || exit 9; exit $rc
  fi
  say "rows in $D/out/$TAG: $(ls $D/out/$TAG | tr '\n' ' ')"
  exit $rc
  ;;
fetch)
  TAG=${2:?tag}; MODE=${3:?mode: case or run}
  case $TAG in *[!a-z0-9-]*) echo "tag: a-z, 0-9 and - only"; exit 2 ;; esac
  case $MODE in case|run) ;; *) echo "mode: case or run"; exit 2 ;; esac
  fetch $TAG $MODE || fail fetch "the rows of $TAG could not be copied back"
  say "rows in $D/out/$TAG: $(ls $D/out/$TAG | tr '\n' ' ')"
  ;;
*) echo "tip1754.sh stage <commit> | go <tag> <budget s> <commit> <mode: case|run> | fetch <tag> <mode>"; exit 2 ;;
esac
