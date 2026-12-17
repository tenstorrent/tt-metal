#!/bin/bash
# Task 2021, body of one broker job on yyz2-c21u08 (FastH3's ErosMax lane): run1998-box.sh with this task's folder,
# driver (drive2021.py; it imports drive1998.py, which reads the T1998_* names) and tree:
#   bash run2021-box.sh <budget s> <job>-<try> [check|-] [tree 12 hex]
# One process (to_qkv hifi2, serving's worker env), no export. Rows: out/<job>/rows.jsonl; a job that ends with 7 is
# sent again as <job>-<next try> (done-<cell> files skip what is finished). It starts only with 201 GiB free.
# Exit: 0 done, 7 stopped or out of time (send again), 6 failed, 3 a file is missing, 75 no room, 2 usage.
set -uo pipefail
START=$(date +%s); BUDGET=${1:?budget s}; L=${2:?label <job>-<try>}; CHECK=${3:--}
T=/mnt/raid/smarton/fasth3-c21u08; Q=$T/t2021; K=91b739f8f40b; B=$T/build-$K; W=$T/tree-${4:-db9c8dcfac1f}
DRV=$Q/job/drive2021.py; IN=$Q/in; V=$T/models/erosmax-v1; MP=$T/models/minimax-h3; PY=$T/venv/bin
LEAFS=$T/cache/dit/minimax-h3; LEAF=comfy_pruned_v1t_40222982712_resident_adaln
FLOOR=205824 # MiB: 201 GiB
free() { df --output=avail -BM /mnt/raid | tail -n 1 | tr -dc 0-9; }
{ [ "$BUDGET" -ge 150 ] && [ "$BUDGET" -le 570 ]; } || { echo "T2021: budget $BUDGET is outside 150..570"; exit 2; }
J=${L%-*}
case "$J" in retime2|web|p43|f31|b10) ;; *) echo "T2021: label $L is not <retime2|web|p43|f31>-<try>"; exit 2 ;; esac
[ "$J" != "$L" ] || { echo "T2021: label $L is not <retime2|web|p43|f31>-<try>"; exit 2; }
for f in $DRV $Q/job/drive1998.py $Q/job/fasth3_ab.py $W/COMMIT $W/pytest.ini $B/build_Release/lib $PY/python $IN/home.png $IN/prompt.txt \
    $V/v1t.safetensors $V/upscaler.safetensors $MP $LEAFS/text_encoder $T/home; do
  [ -e $f ] || { echo "T2021: missing $f"; exit 3; }
done
ls -d $LEAFS/$LEAF/[!.]*/ > /dev/null 2>&1 || { echo "T2021: no leaf $LEAFS/$LEAF"; exit 3; }
O=$Q/out/$J
mkdir -p $Q/cwd $Q/tmp $O
{ [ ! -e $Q/cwd/ttnn ] && [ ! -e $Q/cwd/tt_metal ]; } || { echo "T2021: $Q/cwd holds a tree"; exit 3; }
JOB=${TT_DEVICE_MCP_JOB_TAG:-nojob}; JOB=${JOB%%-*}; DL=$((START + BUDGET - 30))
[ -z "${BROKER_JOB_DEADLINE:-}" ] || [ $((BROKER_JOB_DEADLINE - 30)) -ge $DL ] || DL=$((BROKER_JOB_DEADLINE - 30))
# the clean environment of every python call: nothing of the login shell reaches the model
E=(env -i PATH=$PY:/usr/local/bin:/usr/bin:/bin HOME=$T/home TMPDIR=$Q/tmp LANG=C.UTF-8
  LD_LIBRARY_PATH=$B/build_Release/lib TT_METAL_HOME=$B TT_METAL_KERNEL_PATH=$W PYTHONPATH=$Q/job:$W:$B/ttnn:$B/tools:$B
  PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TT_METAL_CACHE=$T/cache/jit TT_DIT_CACHE_DIR=$T/cache/dit
  MINIMAX_H3_MODEL_PATH=$MP MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1
  H3_TRANSFORMER_FILE=$V/v1t.safetensors H3_TRANSFORMER_LAYOUT=comfy_pruned MINIMAX_H3_LOWRES_UPSCALER=$V/upscaler.safetensors
  H3_SOL_ATTN=0 TT_DIT_HOST_WEIGHT_CACHE=1 TT_METAL_OPERATION_TIMEOUT_SECONDS=60 MINIMAX_H3_AUDIO_T_SHARD=0
  MINIMAX_H3_AGMM_MODE=balanced MINIMAX_H3_FF_UP_MM_FIDELITY=lofi MINIMAX_H3_SDPA_MM_FIDELITY=lofi H3_VAE_TILE_OVERLAP=32
  TT_DEVICE_MCP_JOB_TAG=${TT_DEVICE_MCP_JOB_TAG:-nojob} QUIET_SH=${QUIET_SH:-} QUIET_DIR=${QUIET_DIR:-} QUIET_TAG=${QUIET_TAG:-}
  T1998_IN=$IN T1998_DEADLINE=$DL T1998_JOB=$J T1998_LABEL=$L T1998_EXPORT=0 T2021_KEY=${T2021_KEY:-})
PYT="$PY/python -u -X faulthandler -m pytest -c $W/pytest.ini --rootdir=$W -p conftest -sv -p no:cacheprovider $DRV -k test_t2021"
if [ "$CHECK" = check ]; then
  cd $Q/cwd && exec "${E[@]}" MINIMAX_H3_QKV_MM_FIDELITY=hifi2 T1998_ROOT=$O/check $PYT --collect-only -q
fi
[ -e $O/done ] && { echo "T2021 $L: done already"; exit 0; }
FREE=$(free)
[ "${FREE:-0}" -ge $FLOOR ] || { echo "T2021 $L: /mnt/raid has $FREE MiB free, under $FLOOR (201 GiB): not started"; exit 75; }
STOP=0
trap 'STOP=1; touch $O/stop 2>/dev/null' TERM INT
rm -f $O/stop $O/failed
# this try's rows are the ones after the $N0 rows the earlier tries left
N0=0; [ -e $O/rows.jsonl ] && N0=$(wc -l < $O/rows.jsonl)
new() { tail -n +$((N0 + 1)) $O/rows.jsonl 2>/dev/null; }
PARTS=h
CLK=$(cat /sys/class/tenstorrent/*/tt_aiclk 2>/dev/null | sort -n | sed -n '1p;$p' | tr '\n' ' ')
echo "T2021 $L: box $(hostname -s), tree $(cat $W/COMMIT), build $K, job $JOB, parts '$PARTS', $((DL - $(date +%s))) s, cells done $(ls $O | grep -c '^done-'), chip clock min max $CLK, load1 $(cut -d' ' -f1 /proc/loadavg), /mnt/raid free $FREE MiB, $(TZ=America/Los_Angeles date '+%H:%M:%S PST')"
r=0; RUNLOG=/dev/null
for P in $PARTS; do
  left=$((DL - $(date +%s)))
  [ $left -ge 150 ] || { echo "T2021 $L: part $P not started with $left s left"; break; }
  case $P in h) F=hifi2 ;; l) F=lofi ;; *) echo "T2021 $L: part $P?"; exit 2 ;; esac
  RUNLOG=$O/run-$L-$P-$(TZ=America/Los_Angeles date +%m%d-%H%M%S).log
  ( cd $Q/cwd && exec timeout --foreground -k 10 $((left + 25)) "${E[@]}" MINIMAX_H3_QKV_MM_FIDELITY=$F T1998_PART=$P T1998_ROOT=$O \
    $PYT --timeout=$((left + 20)) > $RUNLOG 2>&1 ) &
  PID=$!
  i=0
  while kill -0 $PID 2> /dev/null; do # a line every 20 s: the broker reaps a job that is silent for 300 s
    sleep 5 &
    wait $!
    i=$((i + 1))
    # a weight cache leaf being written (a staging folder of this job over 256 MiB) means the settings name a leaf the
    # lane does not hold: about 38.6 GiB would follow. Stop the process and remove what it wrote.
    SG=$(find $LEAFS -mindepth 2 -maxdepth 2 -name '.*.staging-*' -newermt "@$START" 2> /dev/null | head -n 1)
    if [ -n "$SG" ] && [ "$(timeout 20 du -sm "$SG" 2> /dev/null | cut -f1)" -ge 256 ] 2> /dev/null; then
      echo "T2021 $L: a new weight cache leaf is being written ($SG): stopped, the job's settings miss the lane's leaf"
      kill $PID 2> /dev/null; wait $PID 2> /dev/null
      rm -rf "$SG"; touch $O/failed
      echo "T2021 $L: removed $SG; /mnt/raid free $(free) MiB"
      exit 6
    fi
    [ $((i % 4)) -eq 0 ] || continue
    NOW=$(free)
    echo "hb $(($(date +%s) - START)) s load1 $(cut -d' ' -f1 /proc/loadavg) free $NOW MiB clips $(new | grep -c '"row": "clip"'): $(tail -n 1 $RUNLOG 2> /dev/null | tr -d '\r' | cut -c1-110)"
    if [ "${NOW:-0}" -lt $FLOOR ] && [ ! -e $O/stop ]; then
      echo "T2021 $L: /mnt/raid has $NOW MiB free, under $FLOOR: the driver stops before its next clip"
      touch $O/stop
    fi
  done
  wait $PID; r=$?
  echo "T2021 $L: part $P (to_qkv $F) pytest rc $r, clip rows so far $(new | grep -c '"row": "clip"'), log $RUNLOG, $(TZ=America/Los_Angeles date '+%H:%M:%S PST')"
  { [ $r = 0 ] && [ $STOP = 0 ] && [ "$(new | grep -c '"row": "cut"')" = 0 ] && [ ! -e $O/failed ]; } || break
done
echo "T2021 $L: clip rows $(new | grep -c '"row": "clip"'), cells done $(ls $O | grep -c '^done-'), $(TZ=America/Los_Angeles date '+%H:%M:%S PST')"
new | grep '"row": "\(load\|cell\|cut\|done\)"' | cut -c1-300
echo "T2021 $L: /mnt/raid free $FREE MiB at start, $(free) MiB at end; jit files newer than the start: $(find $T/cache/jit -type f -newermt "@$START" 2> /dev/null | wc -l); chip clock min max $(cat /sys/class/tenstorrent/*/tt_aiclk 2>/dev/null | sort -n | sed -n '1p;$p' | tr '\n' ' '), load1 $(cut -d' ' -f1 /proc/loadavg)"
CUT=$(new | grep -c '"row": "cut"')
if [ -e $O/done ]; then exit 0; fi
if [ -e $O/failed ] || { [ $r != 0 ] && [ "$CUT" = 0 ]; }; then
  echo "T2021 $L: failed. First error lines:"; grep -n -m 3 -E "Error|FAILED|Traceback|refus" $RUNLOG | cut -c1-300
  echo "T2021 $L: last 20 log lines:"; tail -20 $RUNLOG | cut -c1-300
  exit 6
fi
exit 7
