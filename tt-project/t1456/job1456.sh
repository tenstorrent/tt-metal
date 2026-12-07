#!/bin/bash
# job1456.sh: ONE blx04 broker job for task 1456 (coordinator's update of 13:40 PST 12-07): arm S, then arm O, of
# HyperFlow Flash on the land head. The arms are load-time environment, so each is its own process (run1456.sh),
# both inside one budget of at most 570 s. An arm that ended whole leaves out/<label>/arm.ok and is skipped by a
# later job; a job that cannot fit the next arm ends 7 (resumable), as run1456.sh does when the clock stops it.
# job1456.sh <commit> flashx<k> <budget s, at most 570>|check <S plan>+<O plan> [-]
#   arm S writes /home/smarton/fasth3/data/t1444/out/flashs<k>, arm O .../out/flasho<k>
# T1205_COLLECT=1: CPU only, the driver's imports for both arms. exit: 0 both arms kept, 7 resumable, 6 failed, 2/3 input.
set -o pipefail
START=$(date +%s)
SHA=${1:?commit}; LABEL=${2:?label flashx<k>}; BUDGET=${3:-570}; PLANS=${4:?<S plan>+<O plan>}
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t1444
case $LABEL in flashx?*) K=${LABEL#flashx} ;; *) echo "T1205_INPUT unknown label $LABEL"; exit 2 ;; esac
SPLAN=${PLANS%%+*}; OPLAN=${PLANS#*+}
[ "$SPLAN" != "$PLANS" ] && [ -n "$SPLAN" ] && [ -n "$OPLAN" ] || { echo "T1205_INPUT the plan is not <S plan>+<O plan>"; exit 2; }
if [ "$BUDGET" = check ] || [ "${T1205_COLLECT:-}" = 1 ]; then
  bash $D/run1456.sh $SHA flashs$K $BUDGET "$SPLAN" - || exit $?
  bash $D/run1456.sh $SHA flasho$K $BUDGET "$OPLAN" -; exit $?
fi
[ "$BUDGET" -le 570 ] || { echo "T1205_INPUT budget $BUDGET over 570"; exit 2; }
NEED=150   # a model load and one clip: under this an arm is left to the next job
tree() { local c; for c in $(cat /proc/$1/task/$1/children 2>/dev/null); do tree $c; done; echo $1; }
child=; stop=0
trap 'stop=1; [ -z "$child" ] || kill -TERM $(tree $child) 2>/dev/null' TERM INT
for arm in s o; do
  L=flash$arm$K; plan=$SPLAN; [ $arm = s ] || plan=$OPLAN
  if [ -e $R/out/$L/arm.ok ]; then echo "T1205 $L: kept by an earlier job ($(cat $R/out/$L/arm.ok))"; continue; fi
  left=$((START + BUDGET - $(date +%s)))
  [ $left -ge $NEED ] || { echo "T1205 $L: $left s left, under the $NEED s an arm needs: resumable"; exit 7; }
  bash $D/run1456.sh $SHA $L $left "$plan" - &
  child=$!; rc=0; wait $child || rc=$?
  while kill -0 $child 2>/dev/null; do rc=0; wait $child || rc=$?; done   # a trapped signal ends wait early
  child=
  [ $stop = 0 ] || { echo "T1205 $L: stopped by a signal (rc $rc): resumable"; exit 7; }
  [ $rc = 0 ] || exit $rc
  TZ=America/Los_Angeles date '+%F %H:%M PST' > $R/out/$L/arm.ok
done
echo "T1205 $LABEL: ok (arms S and O kept)"; exit 0
