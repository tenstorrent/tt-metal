#!/bin/bash
# t1931 on yyz2-d30u08 (through the broker only; from task 1930's job1930.sh): the reference voice encoder's rows with
# the time split off against on, one python process (parity1931.py), the serving device set (ring, 4352 B, l1_small
# 32768, 640 MiB). No clip is rendered and no transformer is loaded.
# usage: job1931.sh <tree dir> <sha12> <build dir> [kernel root build dir] [builds: off,on,off2,on2]
# The driver checks the time only between encodes and before a build and then ends by itself (file warmstop, code 7:
# send again with the same tag, finished builds are kept); nothing here cuts python inside an encode.
# Codes: 0 every build ended, 7 stopped on time, 75 nothing opened, 6 failed.
set -uo pipefail
T=/mnt/raid/smarton/fasth3-d30u08; Q=$T/t1931
KP=$T/t1908/tree-c1386094baad
W=${1:?tree}; WANT=${2:?sha}; B=${3:?build}; HB=${4:-$B}; BUILDS=${5:-off,on,off2,on2}
DRV=$Q/bin/parity1931.py; IN=$T/t1891/in
RR=; [ "$HB" = "$B" ] || RR="TT_METAL_RUNTIME_ROOT=$HB"
[ "$(hostname -s)" = bh-glx-803-d30u08 ] || { echo "job1931: not yyz2-d30u08; nothing opened"; exit 75; }
for f in $DRV $IN/male0.wav $IN/female0.wav $IN/male1.wav $IN/female6.wav $W/COMMIT $W/pytest.ini $W/conftest.py \
  $B/build_Release/lib $HB/tt_metal $HB/runtime $KP $T/models/minimax-h3/audio_vae $T/venv/bin/python; do
  [ -e $f ] || { echo "job1931: missing $f; nothing opened"; exit 75; }
done
SHA=$(cut -c1-12 $W/COMMIT); [ "$SHA" = "$WANT" ] || { echo "job1931: tree is $SHA, wanted $WANT; nothing opened"; exit 75; }
N=$(ls /dev/tenstorrent 2> /dev/null | grep -c "^[0-9]"); [ "$N" = 32 ] || { echo "job1931: $N devices, 32 wanted; nothing opened"; exit 75; }
if [ -n "${TT_VISIBLE_DEVICES+x}" ]; then
  [ -n "$TT_VISIBLE_DEVICES" ] || { echo "job1931: devices are masked here; nothing opened"; exit 75; }
  MASK="TT_VISIBLE_DEVICES=$TT_VISIBLE_DEVICES"
else MASK=; fi
NOW=$(date +%s); DL=$((${BROKER_JOB_DEADLINE:-$((NOW + 540))} - 30)); left=$((DL - NOW))
[ $left -ge 200 ] || { echo "job1931: only $left s left; nothing opened"; exit 75; }
O=$Q/out/${BROKER_JOB_TAG:-run}; mkdir -p $O $Q/cwd $Q/home $T/tmp/job; rm -f $O/stop $O/warmstop $O/failed
exec > >(tee -a $O/job.log) 2>&1
STOP=0; PID=
trap 'STOP=1; touch $O/stop; [ -n "$PID" ] && kill -TERM $PID 2> /dev/null' TERM INT HUP; trap ":" PIPE
RUNLOG=$O/run-$(date +%H%M%S).log; t0=$(date +%s)
echo "=== job1931 $(date -u +%FT%TZ) tree $SHA host libraries $(basename $B) kernel root $(basename $HB) builds $BUILDS left $left s load $(cut -d" " -f1 /proc/loadavg)"
PYT="$T/venv/bin/python -u -X faulthandler -m pytest -c $W/pytest.ini --rootdir=$W -p conftest -sv -p no:cacheprovider $DRV -k test_t1931"
(cd $Q/cwd && exec env -i PATH=$T/venv/bin:/usr/local/bin:/usr/bin:/bin HOME=$Q/home TMPDIR=$T/tmp/job LANG=C.UTF-8 \
  LD_LIBRARY_PATH=$B/build_Release/lib TT_METAL_HOME=$HB TT_METAL_KERNEL_PATH=$KP PYTHONPATH=$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 \
  HF_HUB_OFFLINE=1 TT_METAL_CACHE=$T/cache/jit TT_DIT_CACHE_DIR=$T/cache/dit $MASK $RR \
  MINIMAX_H3_MODEL_PATH=$T/models/minimax-h3 TT_METAL_OPERATION_TIMEOUT_SECONDS=60 \
  T1931_ROOT=$O T1931_IN=$IN T1931_BUILDS=$BUILDS T1931_STOP_AT=$((DL - 40)) T1931_BUILD_NEED=330 \
  nice -n 5 $PYT --timeout=0 > $RUNLOG 2>&1) &
PID=$!; wait $PID; rc=$?; if [ $STOP = 1 ]; then wait $PID; rc=$?; fi; PID=
echo "=== python rc $rc after $(($(date +%s) - t0)) s, log $RUNLOG, load $(cut -d" " -f1 /proc/loadavg)"
echo "--- first error lines"; grep -n -m 3 -E "Error|FAILED|Traceback|refus|TIMEOUT" $RUNLOG | cut -c1-300
echo "--- rows"; grep -c "T1931 ROW" $RUNLOG
grep -h "T1931 ROW" $RUNLOG | sed "s/^.*T1931 ROW //" | grep -E "\"kind\": \"(start|build|build-end|stopped|failed|done)\"" | cut -c1-300
echo "--- compared: $(grep -c "\"equal\"" $O/rows.jsonl 2> /dev/null) rows, not equal: $(grep -c "\"equal\": false" $O/rows.jsonl 2> /dev/null)"
grep -h "\"equal\": false" $O/rows.jsonl 2> /dev/null | cut -c1-420 | head -n 12
echo "--- kernels"; grep -h "JIT cache stats" $RUNLOG | tail -n 2 | cut -c1-300
echo "--- last 12 lines"; tail -n 12 $RUNLOG | cut -c1-300
[ -e $O/failed ] && exit 6
[ -e $O/warmstop ] && exit 7
[ $rc = 0 ] && [ -e $O/done ] && exit 0
[ $STOP = 1 ] && exit 7
exit 6
