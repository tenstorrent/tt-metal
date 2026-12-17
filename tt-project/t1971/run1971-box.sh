#!/bin/bash
# Task 1971 on the ErosMax lane of yyz2-c21u08 (the broker job's body; sent only with templates/broker-box/send.sh):
#   run1971-box.sh <budget s> <label j17-c1 | j19-c2 | j20-c1 ...>
# j20 (update of 16:03 PST 12-16): seeds 45-50 of fl10p4 and st6, the switch unset (the tree's table) against =0.
# T1971_COLD1_PLAN_S=65: what the cut before a cell counts for a block's first clip (job 332: 130 there sent a warm
# cell to a job of its own); the check before the clip itself keeps 130.
# Runs drive1971.py's cells of job j17 or j19 that have no done-<cell> file yet (device step off, then on, from the
# same noise, in this one job on this one box and head), on the tree of ltx-rt 4f60c90b109a (second-pass sound of
# 8 + 3 and 4 + 3 in it) with the lane's build 91b739f8f40b, weights and caches. Stages nothing. Room: nothing starts
# under 202 GiB free on /mnt/raid, the run is stopped under 201 GiB, the MiB free are printed at start and end.
# A seconds row from here carries the chip clock and the 1-minute load and is never set beside a blx04 row.
# T1971_COLD1_S=130: a block's first clip at a shape this box has not run took 136 s here (6 s warm, task 1999's
# rows), so the driver counts that before it starts one and marks each block that ran once (warm-<block>).
# Exit: 0 the job's cells are done, 7 stopped on time (send again), 6 failed, 3 a file is missing, 75 nothing started.
set -uo pipefail
START=$(date +%s); BUDGET=${1:?budget s}; L=${2:?label}
J=${L%-*}
case "$J" in j17 | j19 | j20 | j21) ;; *) echo "T1971: label $L is not <j17|j19|j20|j21>-<try>"; exit 2 ;; esac
[ "$BUDGET" -ge 150 ] && [ "$BUDGET" -le 570 ] || { echo "T1971: budget $BUDGET not in 150..570"; exit 2; }
T=/mnt/raid/smarton/fasth3-c21u08; Q=$T/t1971; K=91b739f8f40b; B=$T/build-$K; W=$T/tree-4f60c90b109a
V=$T/models/erosmax-v1; IN=$Q/in; DRV=$Q/job/drive1971.py; O=$Q/out/$J
LEAF=$T/cache/dit/minimax-h3/comfy_pruned_v1t_40222982712_resident_adaln
for f in $T/DONE-build-$K $T/DONE-check-$K $V/DONE-v1t $V/v1t.safetensors $V/upscaler.safetensors $W/COMMIT \
    $W/pytest.ini $DRV $Q/job/fasth3_ab.py $IN/home.png $IN/prompt.txt $T/venv/bin/python $T/models/minimax-h3; do
  [ -e $f ] || { echo "T1971: missing $f"; exit 3; }
done
ls -d $LEAF/[!.]*/ > /dev/null 2>&1 || { echo "T1971: the ErosMax leaf is not in $LEAF"; exit 3; }
mkdir -p $Q/run $Q/tmp $O || exit 3
{ [ ! -e $Q/run/ttnn ] && [ ! -e $Q/run/tt_metal ]; } || { echo "T1971: $Q/run holds a tree"; exit 3; }
aiclk() { # the chips' AI clock from sysfs: lowest-highest MHz and the count of chips read
  local f v lo= hi= n=0
  for f in /sys/class/tenstorrent/*/tt_aiclk; do
    read -r v _ 2> /dev/null < "$f" || continue
    [[ $v =~ ^[0-9]+$ ]] || continue
    n=$((n + 1)); [ -n "$lo" ] && [ "$lo" -le "$v" ] || lo=$v; [ -n "$hi" ] && [ "$hi" -ge "$v" ] || hi=$v
  done
  [ $n -gt 0 ] && echo "$lo-${hi}MHz/x$n" || echo na
}
pst() { TZ=America/Los_Angeles date '+%H:%M:%S PST'; }
GIB=1073741824; MIB=1048576; FLOOR=$((201 * GIB)); NEEDG=202
free() { df -B1 --output=avail /mnt/raid | tail -n 1 | tr -d ' '; }
DL=$((START + BUDGET - 30))
RUN=(env -i PATH=$T/venv/bin:/usr/local/bin:/usr/bin:/bin HOME=$T/home TMPDIR=$Q/tmp LANG=C.UTF-8
  LD_LIBRARY_PATH=$B/build_Release/lib TT_METAL_HOME=$B TT_METAL_KERNEL_PATH=$W PYTHONPATH=$W:$B/ttnn:$B/tools:$B
  PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TT_METAL_CACHE=$T/cache/jit TT_DIT_CACHE_DIR=$T/cache/dit
  MINIMAX_H3_MODEL_PATH=$T/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1
  MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 H3_TRANSFORMER_FILE=$V/v1t.safetensors H3_TRANSFORMER_LAYOUT=comfy_pruned
  MINIMAX_H3_LOWRES_UPSCALER=$V/upscaler.safetensors H3_SOL_ATTN=0 TT_DIT_HOST_WEIGHT_CACHE=1
  TT_METAL_OPERATION_TIMEOUT_SECONDS=60 MINIMAX_H3_AUDIO_T_SHARD=0 MINIMAX_H3_QKV_MM_FIDELITY=hifi2
  MINIMAX_H3_AGMM_MODE=balanced MINIMAX_H3_FF_UP_MM_FIDELITY=lofi MINIMAX_H3_SDPA_MM_FIDELITY=lofi
  H3_VAE_TILE_OVERLAP=32 TT_DEVICE_MCP_JOB_TAG=${TT_DEVICE_MCP_JOB_TAG:-nojob} T1971_IN=$IN T1971_ROOT=$O
  T1971_DEADLINE=$DL T1971_JOB=$J T1971_LABEL=$L T1971_EXPORT=1 T1971_COLD1_S=130 T1971_COLD1_PLAN_S=65)
PYT=($T/venv/bin/python -u -X faulthandler -m pytest -c $W/pytest.ini --rootdir=$W -p conftest -sv
  -p no:cacheprovider $DRV -k test_t1971)
[ -e $O/done ] && { echo "T1971 $L: done already"; exit 0; }
A0=$(free)
[[ $A0 =~ ^[0-9]+$ ]] || { echo "T1971 $L: df gave no number: nothing started"; exit 75; }
echo "T1971 $L: free at start $((A0 / MIB)) MiB on /mnt/raid"
[ $A0 -ge $((NEEDG * GIB)) ] || { echo "T1971 $L: free under $NEEDG GiB: nothing started"; exit 75; }
STOP=0
trap 'STOP=1; touch $O/stop 2>/dev/null' TERM INT
rm -f $O/stop $O/failed $O/lowdisk
# this try's rows are the ones after the $N0 rows the earlier tries left
N0=0; [ -e $O/rows.jsonl ] && N0=$(wc -l < $O/rows.jsonl)
left=$((DL - $(date +%s)))
echo "T1971 $L: tree $(cat $W/COMMIT), build $K, $left s, cells done $(ls $O | grep -c '^done-'), aiclk $(aiclk), load1 $(cut -d' ' -f1 /proc/loadavg), $(pst)"
RUNLOG=$O/run-$L-$(TZ=America/Los_Angeles date +%m%d-%H%M%S).log
cd $Q/run || exit 3
timeout --foreground -k 5 $((left + 15)) "${RUN[@]}" "${PYT[@]}" --timeout=$((left + 10)) > $RUNLOG 2>&1 &
PID=$!
( while kill -0 $PID 2> /dev/null; do # the disk guard: under 201 GiB free the run is stopped
    a=$(free)
    if [[ $a =~ ^[0-9]+$ ]] && [ $a -lt $FLOOR ]; then touch $O/lowdisk; kill -TERM $PID 2> /dev/null; break; fi
    sleep 5
  done ) &
WPID=$!
wait $PID; r=$?
[ $STOP = 1 ] && { wait $PID; r=$?; }
kill $WPID 2> /dev/null; wait $WPID 2> /dev/null
if [ -e $O/lowdisk ]; then
  echo "T1971 $L: stopped by the disk guard (free fell under 201 GiB)"; touch $O/failed
fi
new() { tail -n +$((N0 + 1)) $O/rows.jsonl 2> /dev/null; }
echo "T1971 $L: pytest rc $r, clip rows $(new | grep -c '"row": "clip"'), cells done $(ls $O | grep -c '^done-'), aiclk $(aiclk), load1 $(cut -d' ' -f1 /proc/loadavg), log $RUNLOG, $(pst)"
echo "T1971 $L: free at end $(($(free) / MIB)) MiB on /mnt/raid (at start $((A0 / MIB)) MiB)"
new | grep '"row": "\(load\|cell\|cut\|done\)"' | cut -c1-300
CUT=$(new | grep -c '"row": "cut"')
if [ -e $O/done ]; then exit 0; fi
if [ -e $O/failed ] || { [ $r != 0 ] && [ "$CUT" = 0 ]; }; then
  echo "T1971 $L: failed. First error lines:"; grep -n -m 3 -E "Error|FAILED|Traceback|refus" $RUNLOG | cut -c1-300
  echo "T1971 $L: last 20 log lines:"; tail -20 $RUNLOG | cut -c1-300
  exit 6
fi
exit 7
