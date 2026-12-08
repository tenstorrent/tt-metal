#!/bin/bash
# job1463.sh <land head sha> <label mx<k>|wx<k>> <budget s, at most 570>|check <plan> [-]
# ONE blx04 broker job of task 1463 (HyperFlow Flash: the darkening after frame 0), each arm a process of its own
# (run1463.sh) on the same request and start noise:
#   mx<k>: mdev<k>  (arm M-dev: the land head, two-time mix on the device; then the embedding read-back),
#          mhost<k> (arm M-host: scratch commit 975b45d687df, the mix on the host in float64),
#          mdevb<k> (arm M-dev2: the land head again, the run-to-run spread).
#   wx<k>a: flashw<k>a (the swaps: the 8-step HyperFlow built first, then to Flash, back and to Flash again).
#   wx<k>b: e2e<k>b (the tree's own device test), then flashx<k>b (the served single-file model built and loaded
#           only, to Flash, back and to Flash again: one Flash clip, nothing rendered by the file model).
#   wx<k>c: e2e<k>c (the tree's own device test), then flashw<k>c (the swaps of wx<k>a again, on the head after the
#           release() fix, with no hand step in the rig after the way back).
#   wx<k>e: e2e<k>e (task 1484: the tree's own device test alone, on the kernels the earlier jobs left in the cache).
# An arm that ended whole leaves arm.ok in its folder and is skipped by a later job; an arm the clock cannot hold is
# left to the next job (exit 7, as a preempt or a kill is).
# check: the input check of every arm; T1205_COLLECT=1: the CPU-only collect of every arm.
set -o pipefail
START=$(date +%s)
SHA=${1:?commit}; LABEL=${2:?label}; BUDGET=${3:-570}; PLAN=${4:?plan}
D=$(cd "$(dirname "$0")" && pwd); Q=/home/smarton/fasth3/data/t1463
MHOST=975b45d687dfa05db06aa460d544215e9efe3e43   # branch t1463-mhost-scratch: the land head with the host mix back
case $LABEL in
mx?*) K=${LABEL#mx}; ARMS="mdev$K:$SHA mhost$K:$MHOST mdevb$K:$SHA" ;;
wx?*b) K=${LABEL#wx}; ARMS="e2e$K:$SHA flashx$K:$SHA" ;;
wx?*c) K=${LABEL#wx}; ARMS="e2e$K:$SHA flashw$K:$SHA" ;;
wx?*e) K=${LABEL#wx}; ARMS="e2e$K:$SHA" ;;
wx?*) K=${LABEL#wx}; ARMS="flashw$K:$SHA" ;;
*) echo "T1205_INPUT unknown label $LABEL"; exit 2 ;;
esac
if [ "$BUDGET" = check ] || [ "${T1205_COLLECT:-}" = 1 ]; then
  for a in $ARMS; do bash $D/run1463.sh ${a#*:} ${a%%:*} $BUDGET "$PLAN" - || exit $?; done
  exit 0
fi
[ "$BUDGET" -le 570 ] || { echo "T1205_INPUT budget $BUDGET over 570"; exit 2; }
NEED=150   # a model load and one clip: under this an arm is left to the next job
tree() { local c; for c in $(cat /proc/$1/task/$1/children 2>/dev/null); do tree $c; done; echo $1; }
child=; stop=0
trap 'stop=1; [ -z "$child" ] || kill -TERM $(tree $child) 2>/dev/null' TERM INT
for a in $ARMS; do
  L=${a%%:*}; C=${a#*:}
  if [ -e $Q/out/$L/arm.ok ]; then echo "T1205 $L: kept by an earlier job ($(cat $Q/out/$L/arm.ok))"; continue; fi
  left=$((START + BUDGET - $(date +%s)))
  need=$NEED; case $L in e2e*) need=240 ;; flashx*) need=280 ;; esac
  [ $left -ge $need ] || { echo "T1205 $L: $left s left, under the $need s the arm needs: resumable"; exit 7; }
  bash $D/run1463.sh $C $L $left "$PLAN" - &
  child=$!; rc=0; wait $child || rc=$?
  while kill -0 $child 2>/dev/null; do rc=0; wait $child || rc=$?; done   # a trapped signal ends wait early
  child=
  [ $stop = 0 ] || { echo "T1205 $L: stopped by a signal (rc $rc): resumable"; exit 7; }
  [ $rc = 0 ] || exit $rc
  TZ=America/Los_Angeles date '+%F %H:%M PST' > $Q/out/$L/arm.ok
done
echo "T1205 $LABEL: ok (every arm kept)"; exit 0
