#!/bin/bash
# tt-project/t1901/box/r1901.sh <job> <plan file> <fl|ref> [flash|lightx2v|erosmax] [serving]: one timing job of task 1901 on
# yyz2-d30u08: job kinds alternated in one process (first + last, text, first + last, ...).
# The broker kit runs it (templates/broker-box/send.sh -> job.sh -> quiet.sh job -> this); it opens the device only
# inside that broker job. One model load (HyperFlow H3 Flash, tree c1386094baad over build a29b7b89691c, 10 s
# 1344x768, 4 forwards dense, tree defaults, the switches serving sets), the clips of the plan file (drive1901.py),
# then the kit's fresh rows (fresh_rows.py). From task 1893's r1893.sh; no lock or holder check of its own (job.sh's).
# A fifth argument `serving` opens the mesh with the serving worker's device parameters (the second arm: the fabric's
# default 4352 B packet payload, l1_small 32768, a 640 MiB trace region, as task 1891's job g4).
# Codes: 0 all clips; 7 stopped on time (rows so far are kept; a re-send starts the plan again); 75 nothing opened.
set -u
T=/mnt/raid/smarton/fasth3-d30u08
K=$T/t1901 W=$T/tree-c1386094baad B=$T/build-a29b7b89691c F=/mnt/raid/smarton/fasth3-t1793/flash
JOB=${1:?job name} PLAN=$K/${2:?plan file} MODE=${3:?fl or ref} MODEL=${4:-flash} MESH=${5:-}
AD=$T/models/lightx2v-h3-turbo/minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors
V1T=$T/models/v1/v1t.safetensors UP=$T/models/upscaler/upscaler.safetensors
case $MODEL in
  flash) need="$F" mextra="MINIMAX_H3_FLASH_PATH=$F T1809_FLASH=$F" ;;
  lightx2v) need="$AD" mextra="T1901_ADAPTER=$AD MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0" ;;
  erosmax) need="$V1T $UP"
    mextra="H3_TRANSFORMER_LAYOUT=comfy_pruned H3_TRANSFORMER_FILE=$V1T H3_SOL_ATTN=0 H3_VAE_TILE_OVERLAP=32 MINIMAX_H3_QKV_MM_FIDELITY=hifi2 MINIMAX_H3_AGMM_MODE=balanced MINIMAX_H3_FF_UP_MM_FIDELITY=lofi MINIMAX_H3_SDPA_MM_FIDELITY=lofi MINIMAX_H3_LOWRES_UPSCALER=$UP" ;;
  *) echo "r1901: model $MODEL: flash, lightx2v or erosmax"; exit 75 ;;
esac
JOB=${JOB//[!A-Za-z0-9._-]/}
[ "$(hostname -s)" = bh-glx-803-d30u08 ] || { echo "r1901: host $(hostname -s) is not yyz2-d30u08: nothing opened"; exit 75; }
for f in "$PLAN" $K/drive1901.py $K/stage_marks.py $K/fresh_rows.py $W/COMMIT $W/pytest.ini $B/build_Release/lib $need; do
  [ -e "$f" ] || { echo "r1901: $f is missing: nothing opened"; exit 75; }
done
case $MODE in
  fl) extra="T1809_FORWARDS=4" ;;
  ref) extra="MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0 T1809_FORWARDS=4" ;;
  *) echo "r1901: mode $MODE: fl or ref"; exit 75 ;;
esac
if [ -n "${TT_VISIBLE_DEVICES+x}" ]; then
  [ -n "$TT_VISIBLE_DEVICES" ] || { echo "r1901: the devices are hidden from this shell; nothing opened"; exit 75; }
  MASK="TT_VISIBLE_DEVICES=$TT_VISIBLE_DEVICES"
else MASK=; fi
now=$(date +%s)
left=$((${BROKER_JOB_DEADLINE:-$((now + 560))} - now - 8))
[ $left -le 560 ] || left=560
[ $left -ge 150 ] || { echo "r1901: $left s left of the budget: nothing opened"; exit 75; }
O=$K/out/$JOB RUNLOG=$K/jobs/$JOB.log SHA=$(cut -c1-12 $W/COMMIT)
mkdir -p $K/out $K/jobs $K/cwd $K/home $T/tmp/job || exit 75
[ ! -e $O ] || mv $O $O.old-$now
mkdir -p $O
echo "r1901 $JOB: tree $SHA build $(basename $B) mode $MODE model $MODEL plan $(basename $PLAN) left $left s load1 $(cut -d' ' -f1 /proc/loadavg) aiclk $(cat /sys/class/tenstorrent/*/tt_aiclk 2> /dev/null | sort -n | sed -n '1p;$p' | tr '\n' ' ')quiet ${QUIET_SH:+yes}"
cd $K/cwd || exit 75
env -i PATH=$T/venv/bin:/usr/local/bin:/usr/bin:/bin HOME=$K/home TMPDIR=$T/tmp/job LANG=C.UTF-8 \
  LD_LIBRARY_PATH=$B/build_Release/lib TT_METAL_HOME=$B TT_METAL_KERNEL_PATH=$W PYTHONPATH=$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 \
  HF_HUB_OFFLINE=1 TT_METAL_CACHE=$T/cache/jit TT_DIT_CACHE_DIR=$T/cache/dit $MASK \
  MINIMAX_H3_MODEL_PATH=$T/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 $extra \
  $mextra T1901_MODEL=$MODEL T1901_MESH=$MESH T1809_ROOT=$O T1809_MODE=$MODE T1809_ARM=$JOB T1901_PLAN=$PLAN \
  T1809_DEADLINE=$((now + left - 30)) T1809_SHA=$SHA T1809_JOB=${BROKER_JOB_TAG:-$JOB} \
  QUIET_SH=${QUIET_SH:-} QUIET_DIR=${QUIET_DIR:-} QUIET_TAG=${QUIET_TAG:-} \
  nice -n 5 timeout --foreground -k 10 $((left + 25)) $T/venv/bin/python -u -m pytest -c $W/pytest.ini --rootdir=$W -p conftest \
  -sv -p no:cacheprovider $K/drive1901.py -k test_t1901 --timeout=$((left + 20)) > $RUNLOG 2>&1 &
CH=$!
trap 'echo "r1901: asked to end: SIGTERM to the run (pid $CH)"; kill -TERM $CH 2> /dev/null' TERM INT HUP
i=0
while kill -0 $CH 2> /dev/null; do # a line every 20 s: the broker reaps a job that is silent for 300 s
  sleep 5 &
  wait $!
  i=$((i + 1))
  [ $((i % 4)) -ne 0 ] || echo "hb $(($(date +%s) - now)) s load1 $(cut -d' ' -f1 /proc/loadavg): $(tail -n 1 $RUNLOG 2> /dev/null | tr -d '\r' | cut -c1-120)"
done
wait $CH
rc=$?
trap - TERM INT HUP
echo "r1901 $JOB: run ended rc $rc after $(($(date +%s) - now)) s; log $RUNLOG"
grep -a -E 'T1901 (LOAD|STOP|FAILED|TRACE|WATCH)' $RUNLOG | cut -c1-900 | tail -n 16
[ ! -s $O/results.jsonl ] || $T/venv/bin/python -I $K/fresh_rows.py $O/results.jsonl 2>&1 | cut -c1-240
if [ -e $O/done ]; then exit 0; fi
if [ -e $O/stopped ]; then echo "r1901: $(head -c 200 $O/stopped)"; exit 7; fi
tail -n 20 $RUNLOG | cut -c1-300
[ $rc -ne 0 ] || rc=6
exit $rc
