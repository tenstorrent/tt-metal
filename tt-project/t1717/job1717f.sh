#!/bin/bash
# job1717f.sh <tag> <plan> [build]: task 1717's before/after pair as ONE device job on one box: the before arm (ltx-rt
# 2e1ce1686eb7), then the after arm (land head 347da6f53d63: warmup(rungs=...)), each a run of t1717/job1717.sh
# (its own process and model load, the lane lock, the 32-chip check, a stop file), same plan, labels <tag>-before and
# <tag>-after (fresh rows per job: a first request is first only in a process that ran the whole plan). Both arms run
# as a served worker does: serving's rung every 2048 rows (T1707_SERVE=1); T1717_WARM names the two served rungs, which
# only the after tree can bind (the before tree writes a warm_rungs row saying it ran nothing). The pictures, the
# prompt and the 5 s and 8 s soundtracks are read in place from task 1707's folder (same sha256 as ours).
# 565 s for both: the before arm gets at most T1717_BEFORE_S (default 280 s), the after arm what is left
# (150 s at least). A stop signal goes to the running arm's body by pid, and no arm starts after one.
# Writes t1717/res/<tag>: DONE | STOPPED | REFUSED <why> | FAILED with both arms' rc. Exit 0 for all but FAILED (6),
# as task 1707's job1707f.sh: a broker runs its chip check only after a job that failed with chips open.
set -uo pipefail
Q=$(cd "$(dirname "$0")" && pwd)
TAG=${1:?tag}; PLAN=${2:?plan}; shift 2; EXTRA=("$@")
case $TAG in *[!A-Za-z0-9_-]*) echo "job1717f: tag: letters, digits, _ and -"; exit 2 ;; esac
LB=$(printf %s "$TAG" | tr 'A-Z_' 'a-z-'); T=$(dirname "$Q"); I=$T/t1707/in
export T1707_SERVE=1 T1717_WARM=${T1717_WARM:-77824:anc,79872:a5}
export T1707_A5=$I/ref-a5.wav T1707_A8=$I/ref-a8.wav T1707_FIRST=$I/t1663/first.jpg T1707_LAST=$I/t1663/last.jpg T1707_PROMPT=$I/t1663/prompt.txt
mkdir -p $Q/res || exit 3
LAND=347da6f53d63  # the land head: the after arm's tree must be it (COMMIT, and the changed files by sha256), checked here in the job
HC=$(cut -c1-12 $Q/tree-$LAND/COMMIT 2> /dev/null)
if [ "$HC" != $LAND ] || ! (cd $Q/tree-$LAND && sha256sum -c --quiet $Q/land-$LAND.sha256) > /dev/null 2>&1; then
  L="REFUSED tree: tree-$LAND is not the land head (its COMMIT says '$HC', or a file differs from land-$LAND.sha256)"
  echo "$L" > $Q/res/$TAG.tmp && mv $Q/res/$TAG.tmp $Q/res/$TAG; echo "RESULT1717 $TAG $L"; exit 0
fi
echo "job1717f LANDHEAD after arm: tree-$LAND, COMMIT $HC, pipeline_minimax_h3.py sha256 $(sha256sum $Q/tree-$LAND/models/tt_dit/pipelines/minimax_h3/pipeline_minimax_h3.py | cut -c1-16), files as land-$LAND.sha256"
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
arm b $LB-before 2e1ce1686eb7 ${T1717_BEFORE_S:-280}; rb=$?
ra=-1; left=$((565 - ($(date +%s) - S0)))
if [ $TERMED = 0 ] && { [ $rb = 0 ] || [ $rb = 7 ]; } && [ $left -ge 150 ]; then
  arm a $LB-after 347da6f53d63 $left; ra=$?
fi
wb=$(word $rb); wa=$(word $ra)
case "$wb|$wa" in "DONE|DONE") W=DONE ;; *FAILED*) W=FAILED ;; REFUSED*) W=$wb ;; *) W=STOPPED ;; esac
L="$W before=$rb after=$ra head=$LAND held_s=$(($(date +%s) - S0)) end=$(TZ=America/Los_Angeles date '+%H:%M PST') load=$(cut -d' ' -f1 /proc/loadavg)"
echo "$L" > $Q/res/$TAG.tmp && mv $Q/res/$TAG.tmp $Q/res/$TAG
echo "RESULT1717 $TAG $L"
[ "$W" = FAILED ] && exit 6
exit 0
