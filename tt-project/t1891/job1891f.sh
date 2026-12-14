#!/bin/bash
# t1891 Flash job on yyz2-d30u08 (through the broker only): one matched Flash first + last + voice clip an arm, what
# it consumes dumped and compared (drive1891f.py).
# usage: job1891f.sh <tree dir> <sha12> <build dir> <arms>
# arms: boff (the base tree c1386094baad, key =0), off (the fix tree, key =0), on1 (the fix tree, key =1).
# T1891_CMP (dump folders of earlier arms, colon-separated), T1891_MESH and T1891_KEYS go to the driver.
# Codes: 0 every arm ended, 7 stopped on time or an arm raised with no device timeout (the mesh closed; no reset
# needed), 75 nothing opened, 6 an arm hung or ended without a word (the broker resets).
set -uo pipefail
T=/mnt/raid/smarton/fasth3-d30u08; Q=$T/t1891
W=${1:?tree}; WANT=${2:?sha}; B=${3:?build}; ARMS=${4:?arms}
DRV=$Q/bin/drive1891f.py; IN=/mnt/raid/smarton/fasth3-t1793/in/voice; F=/mnt/raid/smarton/fasth3-t1793/flash
KP=$Q/tree-c1386094baad # kernel sources: the same files in both trees, and this path's kernel cache is warm
[ "$(hostname -s)" = bh-glx-803-d30u08 ] || { echo "job1891f: not yyz2-d30u08; nothing opened"; exit 75; }
for f in $DRV $IN/voice.wav $IN/first.png $IN/last.png $IN/prompt.txt $W/COMMIT $W/pytest.ini $KP/COMMIT $B/build_Release/lib \
  $F/ref2va_bf16 $T/models/minimax-h3/text_encoder $T/models/minimax-h3/vae $T/models/minimax-h3/audio_vae $T/venv/bin/python; do
  [ -e $f ] || { echo "job1891f: missing $f; nothing opened"; exit 75; }
done
SHA=$(cut -c1-12 $W/COMMIT); [ "$SHA" = "$WANT" ] || { echo "job1891f: tree is $SHA, not $WANT; nothing opened"; exit 75; }
N=$(ls /dev/tenstorrent 2> /dev/null | grep -c "^[0-9]"); [ "$N" = 32 ] || { echo "job1891f: CHIPS $N of 32; nothing opened"; exit 75; }
if [ -n "${TT_VISIBLE_DEVICES+x}" ]; then
  [ -n "$TT_VISIBLE_DEVICES" ] || { echo "job1891f: devices are masked here; nothing opened"; exit 75; }
  MASK="TT_VISIBLE_DEVICES=$TT_VISIBLE_DEVICES"
else MASK=; fi
NOW=$(date +%s); DL=$((${BROKER_JOB_DEADLINE:-$((NOW + 540))} - 30)); left=$((DL - NOW))
[ $left -ge 300 ] || { echo "job1891f: only $left s left; nothing opened"; exit 75; }
O=$Q/out/${BROKER_JOB_TAG:-run}; mkdir -p $O $Q/cwd $Q/home $T/tmp/job; rm -f $O/stop
exec > >(tee -a $O/job.log) 2>&1
STOP=0; PID=; trap 'STOP=1; touch $O/stop; [ -n "$PID" ] && kill -TERM $PID 2> /dev/null' TERM INT HUP; trap ":" PIPE
PYT="$T/venv/bin/python -u -X faulthandler -m pytest -c $W/pytest.ini --rootdir=$W -p conftest -sv -p no:cacheprovider $DRV -k test_t1891"
EXTRA=${T1891_KEYS:-}; EXTRA=${EXTRA//,/ } # commas: the send kit flattens spaces
coldend() { # <run log>: true when the test's own time limit fired while kernels still compiled (a cold kernel cache):
  # 200 or more kernels compiled, the last one within 20 s of the device close, no device call timed out or threw,
  # and the devices closed. Such an arm is stopped on time (7), not failed (6, which costs the box a reset).
  local a b
  grep -a -q "Failed: Timeout (>" $1 && grep -a -q "Closing devices in cluster completed" $1 || return 1
  grep -a -q -E "TT_THROW|TT_FATAL|T1891 FAILED|TIMEOUT" $1 && return 1
  [ "$(grep -a -c "BuildKernels | compiled" $1)" -ge 200 ] || return 1
  a=$(grep -a "BuildKernels | compiled" $1 | tail -n 1 | grep -o -E "[0-9]{4}-[0-9]{2}-[0-9]{2} [0-9:]{8}" | head -n 1)
  b=$(grep -a "JIT cache stats" $1 | tail -n 1 | grep -o -E "[0-9]{4}-[0-9]{2}-[0-9]{2} [0-9:]{8}" | head -n 1)
  [ -n "$a" ] && [ -n "$b" ] && [ $(($(date -d "$b" +%s) - $(date -d "$a" +%s))) -le 20 ]
}
narms=$(echo $ARMS | tr , "\n" | grep -c .); k=0; bad=0; soft=0
echo "job1891f tree $SHA build $(basename $B) arms $ARMS left $left s load $(cut -d" " -f1 /proc/loadavg)"
for ARM in $(echo $ARMS | tr , " "); do
  [ $STOP = 0 ] || break
  now=$(date +%s); share=$(((DL - now) / (narms - k))); k=$((k + 1)); adl=$((now + share))
  [ $share -ge 300 ] || { echo "job1891f: arm $ARM has only $share s; not started"; break; }
  case $ARM in
    boff) KEY="MINIMAX_H3_AUDIO_T_SHARD=0"; A=boff; [ $SHA = c1386094baad ] || { echo "job1891f: boff is the base tree's arm, this is $SHA"; exit 75; } ;;
    off) KEY="MINIMAX_H3_AUDIO_T_SHARD=0"; A=off; [ $SHA != c1386094baad ] || { echo "job1891f: off is the fix tree's arm"; exit 75; } ;;
    on1) KEY="MINIMAX_H3_AUDIO_T_SHARD=1"; A=on; [ $SHA != c1386094baad ] || { echo "job1891f: the split never runs on the base tree (it hangs there)"; exit 75; } ;;
    *) echo "job1891f: arm $ARM unknown"; exit 75 ;;
  esac
  RUNLOG=$O/run-$ARM-$(TZ=America/Los_Angeles date +%m%d-%H%M%S).log
  (cd $Q/cwd && exec env -i PATH=$T/venv/bin:/usr/local/bin:/usr/bin:/bin HOME=$Q/home TMPDIR=$T/tmp/job LANG=C.UTF-8 \
    LD_LIBRARY_PATH=$B/build_Release/lib TT_METAL_HOME=$B TT_METAL_KERNEL_PATH=$KP PYTHONPATH=$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 \
    HF_HUB_OFFLINE=1 TT_METAL_CACHE=$T/cache/jit TT_DIT_CACHE_DIR=$T/cache/dit $MASK \
    MINIMAX_H3_MODEL_PATH=$T/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 MINIMAX_H3_FLASH_PATH=$F \
    TT_DIT_HOST_WEIGHT_CACHE=1 TT_METAL_OPERATION_TIMEOUT_SECONDS=${T1891_TIMEOUT:-60} $KEY \
    T1891_ROOT=$O T1891_IN=$IN T1891_FLASH=$F T1891_ARM=$A T1891_DEADLINE=$adl T1891_SEED=${T1891_SEED:-51} \
    T1891_WEIGHTS=$Q/bin/weights1906.json T1891_JOB=$Q/bin/job1891f.sh T1891_FLASHCHECK=$Q/flash-ref2va.check $EXTRA \
    nice -n 5 timeout --foreground -k 10 $((share + 20)) $PYT --timeout=$((share + 15)) > $RUNLOG 2>&1) &
  PID=$!; wait $PID; rc=$?; if [ $STOP = 1 ]; then wait $PID; rc=$?; fi; PID=
  echo "=== arm $ARM rc $rc after $(($(date +%s) - now)) s (share $share s) log $RUNLOG"
  echo "--- first error lines"; grep -n -m 3 -E "Error|FAILED|Traceback|refus|TIMEOUT" $RUNLOG | cut -c1-300
  echo "--- rows"; grep -E "T1891 (ROW|FAILED)" $RUNLOG | sed "s/^.*T1891 /T1891 /" | cut -c1-600 | head -n 40
  echo "--- last 20 lines"; tail -n 20 $RUNLOG | cut -c1-300
  if [ -e $O/failed-$A ]; then bad=1; echo "job1891f: arm $ARM hung (a device timeout); later arms not started"; break; fi
  if [ -e $O/soft-$A ]; then soft=1; echo "job1891f: arm $ARM raised with no device timeout and the mesh closed; later arms not started"; break; fi
  if [ $rc != 0 ] && [ ! -e $O/done-$A ] && coldend $RUNLOG; then
    soft=1; touch $O/cold-$A; echo "job1891f: arm $ARM met the test time limit while kernels compiled (a cold kernel cache), no device timeout, mesh closed: stopped on time; later arms not started"; break
  fi
  if [ $rc != 0 ] && [ ! -e $O/done-$A ]; then bad=1; echo "job1891f: arm $ARM ended rc $rc with no row; later arms not started"; break; fi
done
echo "job1891f ends after $(($(date +%s) - NOW)) s load $(cut -d" " -f1 /proc/loadavg)"
[ $bad = 1 ] && exit 6
[ $STOP = 1 ] || [ $soft = 1 ] && exit 7
exit 0
