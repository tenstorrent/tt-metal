#!/bin/bash
# t1891 job on yyz2-d30u08 (through the broker only): the reference voice encode looped, arm off then arm on.
# usage: job1891.sh <tree dir> <sha12> <build dir> <arms, e.g. off,on> [tries per arm]
# arms: off (key =0), offd (off, with T1891_LOAD=dit: no audio decode traces captured at start), on (key unset on a tree whose preset splits), on1 (key =1), def (key unset: the preset's own, off
#   from c1386094baad on). T1891_CLIPS/SEEDS/TRACE/UNTIMED/WARMUP/LOAD/TIMEOUT/KEYS go to the driver (see drive1891.py).
# Codes: 0 every arm ended, 7 stopped on time, 75 nothing opened, 6 an arm failed (a device timeout among them).
set -uo pipefail
T=/mnt/raid/smarton/fasth3-d30u08; Q=$T/t1891
W=${1:?tree}; WANT=${2:?sha}; B=${3:?build}; ARMS=${4:-off,on}; TRIES=${5:-12}
DRV=$Q/bin/drive1891.py; IN=$Q/in
LORA=$T/models/lightx2v-h3-turbo/minimax_h3_ref2v_turbo_4step_v1.0_768p_bf16.safetensors
[ "$(hostname -s)" = bh-glx-803-d30u08 ] || { echo "job1891: not yyz2-d30u08; nothing opened"; exit 75; }
for f in $DRV $IN/male0.wav $IN/female0.wav $IN/first.jpg $IN/last.jpg $IN/prompt.txt $W/COMMIT $W/pytest.ini $B/build_Release/lib \
  $LORA $T/models/minimax-h3/text_encoder $T/models/minimax-h3/vae $T/models/minimax-h3/audio_vae $T/venv/bin/python; do
  [ -e $f ] || { echo "job1891: missing $f; nothing opened"; exit 75; }
done
SHA=$(cut -c1-12 $W/COMMIT); [ "$SHA" = "$WANT" ] || { echo "job1891: tree is $SHA, not $WANT; nothing opened"; exit 75; }
N=$(ls /dev/tenstorrent 2> /dev/null | grep -c "^[0-9]"); [ "$N" = 32 ] || { echo "job1891: CHIPS $N of 32; nothing opened"; exit 75; }
if [ -n "${TT_VISIBLE_DEVICES+x}" ]; then
  [ -n "$TT_VISIBLE_DEVICES" ] || { echo "job1891: devices are masked here; nothing opened"; exit 75; }
  MASK="TT_VISIBLE_DEVICES=$TT_VISIBLE_DEVICES"
else MASK=; fi
# T1891_DL_SLACK: seconds the arms end before the kit's budget (30). f2 (broker job 320) ran 17 of 18 clips at 14.3 s a
# clip on the line fabric and stopped 9 s short of the 95 s a clip must have left (60 s op limit + 15 + 20): 8 gives
# the 18th clip room, and a hang in it still ends about 25 s before the budget.
SL=${T1891_DL_SLACK:-30}; NOW=$(date +%s); DL=$((${BROKER_JOB_DEADLINE:-$((NOW + 540))} - SL)); left=$((DL - NOW))
[ $left -ge 240 ] || { echo "job1891: only $left s left; nothing opened"; exit 75; }
O=$Q/out/${BROKER_JOB_TAG:-run}; mkdir -p $O $Q/cwd $Q/home $T/tmp/job; rm -f $O/stop
exec > >(tee -a $O/job.log) 2>&1
STOP=0; PID=; trap 'STOP=1; touch $O/stop; [ -n "$PID" ] && kill -TERM $PID 2> /dev/null' TERM INT HUP; trap ":" PIPE
PYT="$T/venv/bin/python -u -X faulthandler -m pytest -c $W/pytest.ini --rootdir=$W -p conftest -sv -p no:cacheprovider $DRV -k test_t1891"
# T1891_KEYS: more keys for the run, e.g. "TT_DIT_WARM_BUILD_ONLY=1 LTX_QUALITY=high" (names and values without spaces)
EXTRA=${T1891_KEYS:-}; EXTRA=${EXTRA//,/ } # commas too: the send kit flattens spaces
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
narms=$(echo $ARMS | tr , "\n" | grep -c .); k=0; bad=0; cold=0
echo "job1891 tree $SHA build $(basename $B) arms $ARMS tries $TRIES left $left s load $(cut -d" " -f1 /proc/loadavg)"
for ARM in $(echo $ARMS | tr , " "); do
  [ $STOP = 0 ] || break
  now=$(date +%s); share=$(((DL - now) / (narms - k))); k=$((k + 1))
  # T1891_ARM_S: the share of every arm but the last (f3b gave each arm half: 102 s after a 163 s set-up, no clip)
  [ $k -lt $narms ] && [ -n "${T1891_ARM_S:-}" ] && [ "$T1891_ARM_S" -le $((DL - now - 150)) ] && share=$T1891_ARM_S
  adl=$((now + share))
  [ $share -ge 150 ] || { echo "job1891: arm $ARM has only $share s; not started"; break; }
  ARMX=; case $ARM in off) KEY="MINIMAX_H3_AUDIO_T_SHARD=0" ;; offd) KEY="MINIMAX_H3_AUDIO_T_SHARD=0"; ARMX="T1891_LOAD=dit" ;; on | def) KEY= ;; on1) KEY="MINIMAX_H3_AUDIO_T_SHARD=1" ;; *) echo "job1891: arm $ARM unknown"; exit 75 ;; esac
  A=$ARM; [ $ARM = on1 ] && A=on; [ $ARM = offd ] && A=off; [ $ARM = def ] && A=${T1891_DEF:-off} # def: the key unset, the tree's preset decides
  RUNLOG=$O/run-$ARM-$(TZ=America/Los_Angeles date +%m%d-%H%M%S).log
  (cd $Q/cwd && exec env -i PATH=$T/venv/bin:/usr/local/bin:/usr/bin:/bin HOME=$Q/home TMPDIR=$T/tmp/job LANG=C.UTF-8 \
    LD_LIBRARY_PATH=$B/build_Release/lib TT_METAL_HOME=$B TT_METAL_KERNEL_PATH=$W PYTHONPATH=$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 \
    HF_HUB_OFFLINE=1 TT_METAL_CACHE=$T/cache/jit TT_DIT_CACHE_DIR=$T/cache/dit $MASK \
    MINIMAX_H3_MODEL_PATH=$T/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 H3_SOL_ATTN=0 \
    MINIMAX_H3_LOWRES_STEPS=0 MINIMAX_H3_VIDEO_SHIFT=12.0 MINIMAX_H3_AUDIO_SHIFT=3.0 TT_DIT_HOST_WEIGHT_CACHE=1 \
    TT_METAL_OPERATION_TIMEOUT_SECONDS=${T1891_TIMEOUT:-60} $KEY \
    T1891_ROOT=$O T1891_IN=$IN T1891_LORA=$LORA T1891_ARM=$A T1891_DEADLINE=$adl T1891_TRIES=$TRIES \
    T1891_VOICES=${T1891_VOICES:-male0,female0} T1891_LOAD=${T1891_LOAD:-dit,traces} T1891_PIPE=${T1891_PIPE:-0} \
    T1891_CLIPS=${T1891_CLIPS:-0} T1891_SEEDS=${T1891_SEEDS:-42} T1891_WARMUP=${T1891_WARMUP:-0} T1891_TRACE=${T1891_TRACE:-0} \
    T1891_UNTIMED=${T1891_UNTIMED:-1} T1891_FIRST_CLIP_S=${T1891_FIRST_CLIP_S:-200} \
    QUIET_SH=${QUIET_SH:-} QUIET_DIR=${QUIET_DIR:-} QUIET_TAG=${QUIET_TAG:-} $EXTRA $ARMX \
    nice -n 5 timeout --foreground -k 10 $((share + SL / 2 + 5)) $PYT --timeout=$((share + SL / 2)) > $RUNLOG 2>&1) &
  PID=$!; wait $PID; rc=$?; if [ $STOP = 1 ]; then wait $PID; rc=$?; fi; PID=
  echo "=== arm $ARM rc $rc after $(($(date +%s) - now)) s (share $share s) log $RUNLOG"
  echo "--- first error lines"; grep -n -m 3 -E "Error|FAILED|Traceback|refus|TIMEOUT" $RUNLOG | cut -c1-300
  echo "--- rows"; grep -E "T1891 (ROW|FAILED)" $RUNLOG | sed "s/^.*T1891 /T1891 /" | cut -c1-420 | head -n 40
  echo "--- last 20 lines"; tail -n 20 $RUNLOG | cut -c1-300
  if [ ! -e $O/failed-$A ] && [ $rc != 0 ] && [ ! -e $O/done-$A ] && ! grep -q -E '"kind": "(hang|error)"' $O/rows.jsonl && coldend $RUNLOG; then
    cold=1; touch $O/cold-$A; echo "job1891: arm $ARM met the test time limit while kernels compiled (a cold kernel cache), no device timeout, mesh closed: stopped on time; later arms not started"; break
  fi
  if [ -e $O/failed-$A ] || { [ $rc != 0 ] && [ ! -e $O/done-$A ]; }; then bad=1; echo "job1891: arm $ARM failed; later arms not started"; break; fi
done
echo "job1891 ends after $(($(date +%s) - NOW)) s load $(cut -d" " -f1 /proc/loadavg)"
[ $bad = 1 ] && exit 6
[ $STOP = 1 ] || [ $cold = 1 ] && exit 7
exit 0
