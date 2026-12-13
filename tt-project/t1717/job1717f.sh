#!/bin/bash
# job1717f.sh <tag> <plan> [build]: task 1717's before/after pair as ONE device job on one box: the before arm (ltx-rt
# 2e1ce1686eb7), then the after arm (land head a4e6f5094eea: the 80896 ref2va rung), each a run of t1717/job1717.sh
# (its own process and model load, the lane lock, the 32-chip check, a stop file), same plan, labels pair-before and
# pair-after. 565 s for both: the before arm gets at most T1717_BEFORE_S (default 270 s), the after arm what is left
# (150 s at least). A stop signal goes to the running arm's body by pid, and no arm starts after one.
# Writes t1717/res/<tag>: DONE | STOPPED | REFUSED <why> | FAILED with both arms' rc. Exit 0 for all but FAILED (6),
# as task 1707's job1707f.sh: a broker runs its chip check only after a job that failed with chips open.
set -uo pipefail
Q=$(cd "$(dirname "$0")" && pwd)
TAG=${1:?tag}; PLAN=${2:?plan}; shift 2; EXTRA=("$@")
case $TAG in *[!A-Za-z0-9_-]*) echo "job1717f: tag: letters, digits, _ and -"; exit 2 ;; esac
mkdir -p $Q/res || exit 3
S0=$(date +%s); C=0; TERMED=0
trap 'TERMED=1; [ $C -gt 0 ] && kill -TERM $C 2> /dev/null' TERM HUP INT
arm() {  # arm <b|a> <label> <tree, 12 hex> <budget s>
  local rc r2
  T1717_TREE=$3 bash $Q/job1717.sh run "$TAG$1" "$4" "$2" ref "$PLAN" ${EXTRA[@]+"${EXTRA[@]}"} &
  C=$!
  while :; do wait $C; rc=$?; kill -0 $C 2> /dev/null || break; done
  if [ $rc -gt 128 ]; then wait $C; r2=$?; [ $r2 = 127 ] || rc=$r2; fi
  C=0; return $rc
}
word() { case $1 in 0) echo DONE ;; 7) echo STOPPED ;; 75) echo "REFUSED busy" ;; 4) echo "REFUSED chips" ;; 3) echo "REFUSED missing" ;; 2) echo "REFUSED usage" ;; -1) echo NOT-RUN ;; *) echo FAILED ;; esac; }
arm b pair-before 2e1ce1686eb7 ${T1717_BEFORE_S:-270}; rb=$?
ra=-1; left=$((565 - ($(date +%s) - S0)))
if [ $TERMED = 0 ] && { [ $rb = 0 ] || [ $rb = 7 ]; } && [ $left -ge 150 ]; then
  arm a pair-after a4e6f5094eea $left; ra=$?
fi
wb=$(word $rb); wa=$(word $ra)
case "$wb|$wa" in "DONE|DONE") W=DONE ;; *FAILED*) W=FAILED ;; REFUSED*) W=$wb ;; *) W=STOPPED ;; esac
L="$W before=$rb after=$ra held_s=$(($(date +%s) - S0)) end=$(TZ=America/Los_Angeles date '+%H:%M PST') load=$(cut -d' ' -f1 /proc/loadavg)"
echo "$L" > $Q/res/$TAG.tmp && mv $Q/res/$TAG.tmp $Q/res/$TAG
echo "RESULT1717 $TAG $L"
[ "$W" = FAILED ] && exit 6
exit 0
