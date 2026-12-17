#!/bin/bash
# Task 2075: one blx04 broker job = the H3 picture decoder alone on picture latents already on disk (no render, no
# transformer, no sound): which decode setting, if any, makes the 17-frame step on still lines of job 432's control.
#   job2075.sh <phase> <budget seconds>
# Phase dec1: v6's latents as job 432 ran, the authors' no-voice latents through the same decoder, then one setting
# changed at a time. Phase float1: the float path (tiles blended and clips joined on the host). Arms: drive2075.py.
# An arm with its json on disk is skipped, so a resend resumes. Exit 0 = phase complete, 7 = more to do, 6 = failed.
# From tt-project/t2069/job2069.sh. Tree and build: the ones job 432 ran (read only, no bytecode written).
set -uo pipefail
START=$(date +%s)
PHASE=${1:?phase}; BUDGET=${2:?budget}
[ "$BUDGET" -ge 150 ] && [ "$BUDGET" -le 570 ] || { echo "job2075: budget 150..570, got $BUDGET"; exit 2; }
case $PHASE in
  dec1) ARMS=v6-asrun,t6-asrun,au-asrun,v6-ov32,v6-shift1,v6-hifi4,v6-gather,v6-neighbor;;
  float1) ARMS=v6-float;;
  *) echo "job2075: unknown phase $PHASE"; exit 2;;
esac
Q=/home/smarton/fasth3/data/t2075; D=$Q/kit; O=$Q/out/$PHASE
PYBIN=/home/smarton/fasth3/tt-metal/python_env/bin; MP=/home/smarton/models/minimax-h3
W=/home/smarton/fasth3/data/t2069/tree-2e7c94ca15d4; B=/home/smarton/fasth3/data/builds/91b739f8f40b
DRV=$D/drive2075.py
for f in $W/pytest.ini $B/build_Release/lib $DRV $MP/vae /home/smarton/fasth3/data/flash-fl-voice-packet/v6/dump/vae-latent.npy \
         /home/smarton/fasth3/data/flash-authors-ref/relay/ref-fl-s42-f4/final-latents.pt; do
  [ -e $f ] || { echo "job2075: missing $f"; exit 3; }
done
JOB=${BROKER_JOB_TAG:-${TT_DEVICE_MCP_JOB_TAG:-nojob}}; JOB=${JOB%%-*}
source $PYBIN/activate
source /home/smarton/fasth3/data/t2029/unset.inc
export LD_LIBRARY_PATH=$B/build_Release/lib TT_METAL_HOME=$B PYTHONDONTWRITEBYTECODE=1 TMPDIR=$Q/tmp HF_HUB_OFFLINE=1
export PYTHONPATH=$W:$B/ttnn:$B/tools MINIMAX_H3_MODEL_PATH=$MP TT_DIT_CACHE_DIR=$Q/dit_cache
mkdir -p $Q/cwd $Q/tmp $Q/dit_cache $O; rm -f $O/stop
[ -e $O/complete-$PHASE ] && { echo "job2075: $PHASE complete already"; exit 0; }
[ -e $O/failed-$PHASE ] && { echo "job2075: $PHASE failed before: $(head -c 300 $O/failed-$PHASE)"; exit 6; }
TRIES=$(( $(cat $O/tries-$PHASE 2>/dev/null || echo 0) + 1 )); echo $TRIES > $O/tries-$PHASE
JDL=$((START + BUDGET - 30))
if [ -n "${BROKER_JOB_DEADLINE:-}" ] && [ $((BROKER_JOB_DEADLINE - 30)) -lt $JDL ]; then JDL=$((BROKER_JOB_DEADLINE - 30)); fi
trap 'touch $O/stop 2>/dev/null' TERM INT
left=$((JDL - $(date +%s))); [ $left -ge 120 ] || { echo "job2075: only $left s left"; exit 7; }
RUNLOG=$O/run-$PHASE-$(TZ=America/Los_Angeles date +%m%d-%H%M%S).log
echo "job2075: phase $PHASE job $JOB try $TRIES arms $ARMS left $left s log $RUNLOG"
( cd $Q/cwd; export T2075_OUT=$O T2075_ARMS=$ARMS T2075_DEADLINE=$JDL T2075_JOB=$JOB
  exec nice -n 5 timeout --foreground -k 10 $((left + 25)) $PYBIN/python -u -X faulthandler -m pytest -c $W/pytest.ini --rootdir=$W \
    -p conftest -sv -p no:cacheprovider $DRV -k test_t2075 --timeout=$((left + 20)) > $RUNLOG 2>&1 ) &
PID=$!; wait $PID; rc=$?; [ -e $O/stop ] && { wait $PID; rc=$?; }
grep -n -m 3 -E "Traceback|Error|FAILED|refus" $RUNLOG | cut -c1-300
grep -E "^T2075 " $RUNLOG | cut -c1-900 | tail -n 40
echo "job2075: pytest rc $rc, $(( $(date +%s) - START )) s"
if [ -e $O/done ]; then touch $O/complete-$PHASE; echo "job2075: $PHASE complete"; exit 0; fi
if [ $rc -ne 0 ] && [ ! -e $O/stop ] && ! grep -q "^T2075 STOP" $RUNLOG; then
  [ $TRIES -ge 2 ] && { tail -n 20 $RUNLOG | cut -c1-300 > $O/failed-$PHASE; echo "job2075: $PHASE failed twice"; exit 6; }
fi
echo "job2075: $PHASE not complete, send again"; exit 7
