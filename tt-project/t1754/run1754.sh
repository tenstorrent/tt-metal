#!/bin/bash
# t1754, box side (yyz2-d30u08): one hold of the box = one call = one job1754.sh body. Modeled on task 1725's runtip2.sh.
#   run1754.sh <tag> <budget s, at most 570> <tree 12 hex> <mode>
# mode run:  the served-order job (label srvw4def-t1754: warmup(rungs=...) at load, the 16 clips of PLAN, one more
#            warmup, one unload and reload of the reference soundtrack encoder). Clips 1-9 run with the prompt-encode
#            reuse on (the tree's default), clips 10-16 (n) with MINIMAX_H3_PROMPT_REUSE=0; the q clips use a second
#            prompt. All in one process, one model load. keep_audio_encoder stays at the tree's default.
# mode case: the head's own device case (test_audio_minimax_h3.py -k as_the_pipeline_builds_it), 150 s, label case-<tag>.
# Exit: 0 done, 7 out of time, 75 busy, 4 chips missing, 3 a file is missing (nothing opened), 2 usage, 6 failed.
# TERM is passed on to the body. No reset. The rc file is written at every exit after the tag is read.
set -uo pipefail
T=/mnt/raid/smarton/fasth3-d30u08; Q=$T/t1754
PLAN=wanc-s42,a8-s42,a5-s42,a8-s42,anc-s42,anc-s42,a8-s42,a8q-s42,ancq-s42,nanc-s42,na8-s42,na5-s42,na8-s42,nanc-s42,na8q-s42,nancq-s42
[ "$(hostname -s)" = bh-glx-803-d30u08 ] || { echo "run1754: this is $(hostname -s), not yyz2-d30u08"; exit 2; }
TAG=${1:?tag}
case $TAG in *[!a-z0-9-]*) echo "run1754: tag: a-z, 0-9 and - only (it is part of the case label)"; exit 2 ;; esac
CHILD=
mkdir -p $Q/jobs $Q/out || exit 2
echo $$ > $Q/jobs/run-$TAG.pid
trap 'echo $? > $Q/jobs/run-$TAG.rc' EXIT
trap '[ -n "$CHILD" ] && kill -TERM $CHILD 2> /dev/null' TERM HUP INT
BUDGET=${2:-}; TREE=${3:-}; MODE=${4:-}
case $BUDGET in ''|*[!0-9]*) echo "run1754: budget in seconds"; exit 2 ;; esac
[ "$BUDGET" -le 570 ] || { echo "run1754: budget at most 570 s"; exit 2; }
[[ $TREE =~ ^[0-9a-f]{12}$ ]] || { echo "run1754: tree: 12 hex digits of a staged t1754/tree-<commit>"; exit 2; }
case $MODE in case|run) ;; *) echo "run1754: mode: case or run"; exit 2 ;; esac
say() { echo "run1754 $(TZ=America/Los_Angeles date '+%H:%M:%S PST'): $*"; }
HOST="1-min load $(cut -d' ' -f1 /proc/loadavg), free mem $(awk '/MemAvailable/ {printf "%d", $2 / 1048576}' /proc/meminfo) G"
if [ $MODE = case ]; then
  say "case-$TAG, tree $TREE, 150 s, $HOST"
  $Q/job1754.sh case $TAG 150 case-$TAG $TREE & CHILD=$!
else
  O=$Q/out/srvw4def-t1754
  # rows of an earlier process are set aside, finished (.prev) or not (.part): a row here never comes from another
  # process or another tree. Unlike runtip2.sh, a finished folder does not end this call: every call renders.
  if [ -e $O ]; then mv $O $O.$([ -e $O/done ] && echo prev || echo part)$(date +%s) || exit 6; fi
  say "srvw4def-t1754, tree $TREE, $BUDGET s, 16 clips, $HOST"
  $Q/job1754.sh run $TAG $BUDGET srvw4def-t1754 $TREE $PLAN & CHILD=$!
fi
wait $CHILD; rc=$?
while kill -0 $CHILD 2> /dev/null; do wait $CHILD; rc=$?; done
CHILD=
say "job1754.sh $MODE rc $rc"
case $rc in 0|7|75|4|3|2) exit $rc ;; *) exit 6 ;; esac
