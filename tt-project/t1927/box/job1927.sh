#!/bin/bash
# Task 1927 box job (yyz2-d30u08, through tt-buddy's broker): task 1923's job script with the folder t1927 and the
# arms a (3+1 Euler as served) and b (3+1 LCM) only. One process, one model load, task 1923's driver unchanged
# (bin/drive1923.py), raw frames saved per clip. Sized to end by itself inside the body limit: the driver starts no
# clip too close to the deadline and never cuts python inside a forward. A resend with the same tag goes on where
# the last job stopped. args: <tree> <its commit, 12 chars> <build>   env: T1923_SEEDS, T1923_ARMS (optional)
# exit: 0 all clips saved | 7 stopped on time, send again | 75 nothing opened | 6 failed
set -uo pipefail
T=/mnt/raid/smarton/fasth3-d30u08
Q=$T/t1927
KP=$T/t1908/tree-c1386094baad
W=${1:?tree}; WANT=${2:?sha}; B=${3:?build}
HB=$B
DRV=$Q/bin/drive1923.py; IN=$T/t1912/in
V1T=$T/models/v1/v1t.safetensors; UP=$T/models/upscaler/upscaler.safetensors
[ "$(hostname -s)" = bh-glx-803-d30u08 ] || { echo "job1927: not yyz2-d30u08; nothing opened"; exit 75; }
for f in $DRV $IN/prompt.txt $IN/home.png $W/COMMIT $W/pytest.ini $B/build_Release/lib $HB/tt_metal $HB/runtime \
  $V1T $UP $T/models/minimax-h3/transformer $T/models/minimax-h3/text_encoder $T/models/minimax-h3/vae \
  $T/models/minimax-h3/audio_vae $T/venv/bin/python $KP; do
  [ -e $f ] || { echo "job1927: missing $f; nothing opened"; exit 75; }
done
SHA=$(cut -c1-12 $W/COMMIT)
[ "$SHA" = "$WANT" ] || { echo "job1927: tree is $SHA, wanted $WANT; nothing opened"; exit 75; }
N=$(ls /dev/tenstorrent 2> /dev/null | grep -c "^[0-9]")
[ "$N" = 32 ] || { echo "job1927: $N of 32 devices; nothing opened"; exit 75; }
if [ -n "${TT_VISIBLE_DEVICES+x}" ]; then
  [ -n "$TT_VISIBLE_DEVICES" ] || { echo "job1927: devices masked (not inside a broker job); nothing opened"; exit 75; }
  MASK="TT_VISIBLE_DEVICES=$TT_VISIBLE_DEVICES"
else MASK=; fi
NOW=$(date +%s); DL=$((${BROKER_JOB_DEADLINE:-$((NOW + 540))} - 30)); left=$((DL - NOW))
[ $left -ge 200 ] || { echo "job1927: only $left s left; nothing opened"; exit 75; }
O=$Q/out/main
mkdir -p $O $Q/cwd $Q/home $T/tmp/job
rm -f $O/stop $O/stopped $O/failed
exec > >(tee -a $O/job.log) 2>&1
STOP=0; PID=
trap 'STOP=1; touch $O/stop; [ -n "$PID" ] && kill -TERM $PID 2> /dev/null' TERM INT HUP
trap ":" PIPE
PYT="$T/venv/bin/python -u -X faulthandler -m pytest -c $W/pytest.ini --rootdir=$W -p conftest -sv -p no:cacheprovider $DRV -k test_t1923"
# the ErosMax load keys of the serving worker (BASE_MATMUL_ENV, EROS_V1_VAE_ENV, the v1t file, the upscaler)
MENV="H3_TRANSFORMER_FILE=$V1T H3_TRANSFORMER_LAYOUT=comfy_pruned H3_VAE_TILE_OVERLAP=32 MINIMAX_H3_QKV_MM_FIDELITY=hifi2 MINIMAX_H3_AGMM_MODE=balanced MINIMAX_H3_FF_UP_MM_FIDELITY=lofi MINIMAX_H3_SDPA_MM_FIDELITY=lofi MINIMAX_H3_LOWRES_UPSCALER=$UP"
echo "job1927 tree $SHA build $(basename $B) seeds ${T1923_SEEDS:-42,43,44} arms ${T1923_ARMS:-a,b} left $left s load $(cut -d" " -f1 /proc/loadavg) at $(TZ=America/Los_Angeles date +%m-%d\ %H:%M:%S) PST"
RUNLOG=$O/run-$(TZ=America/Los_Angeles date +%m%d-%H%M%S).log
(cd $Q/cwd && exec env -i PATH=$T/venv/bin:/usr/local/bin:/usr/bin:/bin HOME=$Q/home TMPDIR=$T/tmp/job LANG=C.UTF-8 \
  LD_LIBRARY_PATH=$B/build_Release/lib TT_METAL_HOME=$HB TT_METAL_KERNEL_PATH=$KP PYTHONPATH=$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 \
  HF_HUB_OFFLINE=1 TT_METAL_CACHE=$T/cache/jit TT_DIT_CACHE_DIR=$T/cache/dit $MASK \
  MINIMAX_H3_MODEL_PATH=$T/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 H3_SOL_ATTN=0 \
  $MENV TT_DIT_HOST_WEIGHT_CACHE=1 \
  TT_METAL_OPERATION_TIMEOUT_SECONDS=60 MINIMAX_H3_AUDIO_T_SHARD=0 \
  QUIET_SH=${QUIET_SH:-} QUIET_DIR=${QUIET_DIR:-} QUIET_TAG=${QUIET_TAG:-} \
  T1923_ROOT=$O T1923_IN=$IN T1923_DEADLINE=$DL T1923_SEEDS=${T1923_SEEDS:-42,43,44} T1923_ARMS=${T1923_ARMS:-a,b} \
  nice -n 5 $PYT --timeout=0 > $RUNLOG 2>&1) &
PID=$!; wait $PID; rc=$?; if [ $STOP = 1 ]; then wait $PID; rc=$?; fi; PID=
echo "=== rc $rc after $(($(date +%s) - NOW)) s log $RUNLOG"
echo "--- first error lines"; grep -n -m 3 -E "Error|FAILED|Traceback|refus|TIMEOUT" $RUNLOG | cut -c1-300
echo "--- rows"; grep -E "T1923 (ROW|FAILED)" $RUNLOG | sed "s/^.*T1923 /T1923 /" | cut -c1-330 | head -n 24
echo "--- adaln"; grep -i "adaLN tables" $RUNLOG | cut -c1-200 | head -n 8
echo "--- last 12 lines"; tail -n 12 $RUNLOG | cut -c1-300
echo "job1927 ends after $(($(date +%s) - NOW)) s load $(cut -d" " -f1 /proc/loadavg) clips saved $(ls $O/done-*.json 2> /dev/null | wc -l)"
[ -e $O/failed ] && exit 6
[ -e $O/done ] && exit 0
{ [ -e $O/stopped ] || [ -e $O/stop ]; } && exit 7
exit 6
