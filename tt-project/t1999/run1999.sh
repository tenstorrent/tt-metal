#!/bin/bash
# Task 1999, body of one yyz2-c21u08 broker job (sent with templates/broker-box/send.sh, which wraps it in job.sh):
#   bash run1999.sh <budget s> <label> [build|check]
# ErosMax web default (v1t, 8 small + 3 full LCM), 5 s start picture 1344x768, seed 42: the st5 "off" block of task
# 1991's blx04 job j1 (job/drive1999.py = drive1991.py with st5's sides cut to off; tx5 is skipped by
# out/j1/done-tx5), on the lane's build-91b739f8f40b with tree-b8e76868a126. The env block is run1991.sh's with the
# lane's paths, started with env -i as the lane's job1593.sh does.
# build: only loads the pipeline (T1991_FIRST_S=9999). The load converts v1t and writes its DiT cache leaf (38.6 GiB,
#   one shot, no resume: a kill mid-write leaves a .<leaf>.staging-* folder, which the next build try removes), then
#   the driver writes a cut row and this ends with 7.
# check: only collects the test (imports the tree; opens no device).
# Exit: 0 done, 7 stopped, out of time or build ended (send again), 6 failed, 3 a file is missing, 2 usage.
set -uo pipefail
START=$(date +%s); BUDGET=${1:?budget s}; L=${2:?label}; MODE=${3:--}
T=/mnt/raid/smarton/fasth3-c21u08; Q=$T/t1999; K=91b739f8f40b; B=$T/build-$K; W=$T/tree-b8e76868a126
V=$T/models/erosmax-v1; IN=$Q/in; DRV=$Q/job/drive1999.py; O=$Q/out/j1
LEAFS=$T/cache/dit/minimax-h3; LEAF=comfy_pruned_v1t_40222982712_resident_adaln
# the leaf proper is one folder below (TP4_0_SP8_1_mesh4x8_bf16), written as .<name>.staging-<pid>-<hex> beside it
leafok() { ls -d $LEAFS/$LEAF/[!.]*/ > /dev/null 2>&1; }
stag() { ls -d $LEAFS/$LEAF/.*.staging-* 2> /dev/null; }
case $MODE in -|build|check) ;; *) echo "usage: run1999.sh <budget s> <label> [build|check]"; exit 2 ;; esac
for f in $T/DONE-build-$K $T/DONE-check-$K $V/DONE-v1t $V/v1t.safetensors $V/upscaler.safetensors $W/COMMIT \
    $W/pytest.ini $DRV $Q/job/fasth3_ab.py $IN/home.png $IN/prompt.txt $T/venv/bin/python $T/models/minimax-h3; do
  [ -e $f ] || { echo "T1999: missing $f"; exit 3; }
done
[ $MODE != - ] || leafok || { echo "T1999: no leaf $LEAFS/$LEAF: send the build job first"; exit 3; }
mkdir -p $Q/run $Q/tmp $O || exit 3
{ [ ! -e $Q/run/ttnn ] && [ ! -e $Q/run/tt_metal ]; } || { echo "T1999: $Q/run holds a tree"; exit 3; }
touch $O/done-tx5
aiclk() { # min-max MHz x chips, read only (templates/broker-box/quiet.sh)
  local f v lo= hi= n=0
  for f in /sys/class/tenstorrent/*/tt_aiclk; do
    read -r v _ 2> /dev/null < "$f" || continue
    [[ $v =~ ^[0-9]+$ ]] || continue
    n=$((n + 1)); [ -n "$lo" ] && [ "$lo" -le "$v" ] || lo=$v; [ -n "$hi" ] && [ "$hi" -ge "$v" ] || hi=$v
  done
  [ $n -gt 0 ] && echo "$lo-${hi}MHz/x$n" || echo na
}
pst() { TZ=America/Los_Angeles date '+%H:%M:%S PST'; }
DL=$((START + BUDGET - 30))
EXTRA=(); [ $MODE = build ] && EXTRA=(T1991_FIRST_S=9999)
RUN=(env -i PATH=$T/venv/bin:/usr/local/bin:/usr/bin:/bin HOME=$T/home TMPDIR=$Q/tmp LANG=C.UTF-8
  LD_LIBRARY_PATH=$B/build_Release/lib TT_METAL_HOME=$B TT_METAL_KERNEL_PATH=$W PYTHONPATH=$W:$B/ttnn:$B/tools:$B
  PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TT_METAL_CACHE=$T/cache/jit TT_DIT_CACHE_DIR=$T/cache/dit
  MINIMAX_H3_MODEL_PATH=$T/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1
  MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 H3_TRANSFORMER_FILE=$V/v1t.safetensors H3_TRANSFORMER_LAYOUT=comfy_pruned
  MINIMAX_H3_LOWRES_UPSCALER=$V/upscaler.safetensors H3_SOL_ATTN=0 TT_DIT_HOST_WEIGHT_CACHE=1
  TT_METAL_OPERATION_TIMEOUT_SECONDS=60 MINIMAX_H3_AUDIO_T_SHARD=0 MINIMAX_H3_QKV_MM_FIDELITY=hifi2
  MINIMAX_H3_AGMM_MODE=balanced MINIMAX_H3_FF_UP_MM_FIDELITY=lofi MINIMAX_H3_SDPA_MM_FIDELITY=lofi
  H3_VAE_TILE_OVERLAP=32 TT_DEVICE_MCP_JOB_TAG=${TT_DEVICE_MCP_JOB_TAG:-nojob} T1991_IN=$IN T1991_ROOT=$O
  T1991_DEADLINE=$DL T1991_JOB=j1 T1991_LABEL=$L T1991_EXPORT=1)
PYT=($T/venv/bin/python -u -X faulthandler -m pytest -c $W/pytest.ini --rootdir=$W -p conftest -sv
  -p no:cacheprovider $DRV -k test_t1991)
if [ $MODE = check ]; then cd $Q/run && exec "${RUN[@]}" T1991_ROOT=$O/check "${PYT[@]}" --collect-only -q; fi
[ -e $O/done ] && { echo "T1999 $L: done already"; exit 0; }
if [ $MODE = build ]; then
  leafok && { echo "T1999 $L: the leaf is there already"; exit 7; }
  for d in $(stag); do [ -d "$d" ] && { echo "T1999 $L: removing the left-over $d"; rm -rf "$d"; }; done
fi
# Disk rule (message id 6345: /mnt/raid keeps at least 200 G free at every moment): no start without room, and a
# watcher that stops the run when free space falls under 201 GiB (other jobs write on this disk too).
GIB=1073741824; FLOOR=$((201 * GIB)); NEEDG=202; [ $MODE = build ] && NEEDG=242 # build: 38.6 GiB leaf + 203
free() { df -B1 --output=avail /mnt/raid | tail -n 1 | tr -d ' '; }
A0=$(free); [[ $A0 =~ ^[0-9]+$ ]] || { echo "T1999 $L: df gave no number"; exit 75; }
[ $A0 -ge $((NEEDG * GIB)) ] || { echo "T1999 $L: free $((A0 / GIB)) GiB under the $NEEDG GiB this $MODE job needs: nothing started"; exit 75; }
STOP=0
trap 'STOP=1; touch $O/stop 2>/dev/null' TERM INT
rm -f $O/stop $O/failed $O/lowdisk
N0=0; [ -e $O/rows.jsonl ] && N0=$(wc -l < $O/rows.jsonl)
left=$((DL - $(date +%s)))
echo "T1999 $L ($MODE): tree $(cat $W/COMMIT), build $K, $left s, aiclk $(aiclk), load1 $(cut -d' ' -f1 /proc/loadavg), $(pst)"
RUNLOG=$O/run-$L-$(TZ=America/Los_Angeles date +%m%d-%H%M%S).log
cd $Q/run || exit 3
timeout --foreground -k 5 $((left + 15)) "${RUN[@]}" "${EXTRA[@]}" "${PYT[@]}" --timeout=$((left + 10)) \
  > $RUNLOG 2>&1 &
PID=$!
( while kill -0 $PID 2> /dev/null; do
    a=$(free)
    if [[ $a =~ ^[0-9]+$ ]] && [ $a -lt $FLOOR ]; then touch $O/lowdisk; kill -TERM $PID 2> /dev/null; break; fi
    sleep 5
  done ) &
WPID=$!
wait $PID; r=$?
[ $STOP = 1 ] && { wait $PID; r=$?; }
kill $WPID 2> /dev/null; wait $WPID 2> /dev/null
if [ -e $O/lowdisk ]; then
  sleep 6; for d in $(stag); do [ -d "$d" ] && rm -rf "$d"; done
  echo "T1999 $L: stopped by the disk guard (free fell under 201 GiB); staging removed, free now $(($(free) / GIB)) GiB"; touch $O/failed
fi
new() { tail -n +$((N0 + 1)) $O/rows.jsonl 2> /dev/null; }
echo "T1999 $L: pytest rc $r, clip rows $(new | grep -c '"row": "clip"'), aiclk $(aiclk), load1 $(cut -d' ' -f1 /proc/loadavg), log $RUNLOG, $(pst)"
new | grep '"row": "\(load\|cell\|cut\|done\)"' | cut -c1-300
new | grep '"row": "clip"' | sed 's/"env": {[^}]*}, //; s/"sections_s": {[^}]*}, //; s/"step_end_s": \[[^]]*\], //' | cut -c1-420
if [ $MODE = build ]; then
  echo "T1999 $L: leaf $(leafok && echo written || echo MISSING), left-over staging folders $(stag | wc -l), free $(df -BG --output=avail /mnt/raid | tail -n 1 | tr -d ' ')"
fi
CUT=$(new | grep -c '"row": "cut"')
if [ -e $O/done ]; then exit 0; fi
if [ -e $O/failed ] || { [ $r != 0 ] && [ "$CUT" = 0 ]; }; then
  echo "T1999 $L: failed. First error lines:"; grep -n -m 3 -E "Error|FAILED|Traceback|refus" $RUNLOG | cut -c1-300
  echo "T1999 $L: last 20 log lines:"; tail -20 $RUNLOG | cut -c1-300
  exit 6
fi
exit 7
