#!/bin/bash
# Task 2056, body of one broker job on yyz2-c21u08 (FastH3's lane), sent with templates/broker-box/send.sh and
# BROKER_BOX_QUIET=1 (chain2056-box.sh):
#   bash run2056-box.sh <lx|hf|lx-b10|hf-b10> <budget s 150..570> [check]
# <model>-b10: the 10-at-once job of that model (drive2056.py _run_batch: per arm one untimed clip, then 10 requests
# back to back, both arms in the one job; rows only, in out/<model>-b10; no clip is kept).
# The decode tile overlap pair on one model, 10 s 1344x768 from a start picture: arm srv (the key unset, the VAE's own
# 64) and arm ov32 (32) in ONE python process, each arm a block. drive2056.py sets the key in os.environ before
# each clip, so the key is never in the job's env. lx: LightX2V h3-fast, 4 forwards. hf: HyperFlow h3-hyperflow,
# 8 forwards. This is task 2054's run2054-box.sh with this task's folder and driver, on its tree and build, read only
# ($W/COMMIT: d6bd9cd803a3, build 91b739f8f40b), without that script's ErosMax settings (ErosMax file and layout, low-res
# upscaler, balanced pins, lofi matmuls, to_qkv fidelity) and with HyperFlow's env of task 2010's run2010-box.sh.
# Rows, clips and logs go to out/<model>, the folder every send of the model shares: a seed with both clips there is
# skipped, so a job that ends with 7 is sent again unchanged.
# QUIET: drive2056.py does not call quiet.sh, so this script writes the marks of the QUIET row, each within 5 s of the
# driver's row: the start mark once the job's warm clips are done (the load as it is then: QUIET_WAIT_S=0, since the
# driver does not wait at a gate), an end mark after each timed clip.
# No weight cache leaf is written: the driver refuses (its _no_leaf), so 2054's staging-folder guard is not here.
# `check` only collects the test (imports the tree; opens no device).
# Room: /mnt/raid keeps 200 G free (message id 6345). The job stages nothing; it writes rows, logs, six clips with
# their arrays (about 100 MB a model) and jit kernels. It starts only with 201 GiB or more free, asks the driver to
# stop before the next clip when the free room falls under that, and prints the MiB free at its start and end.
# Exit: 0 complete, 7 cut by the budget or a stop (send the same job again), 6 failed, 3 a file is missing,
#       75 no room (nothing opened), 2 usage. Never over 600 s: the body's budget is 570 s at most.
set -uo pipefail
START=$(date +%s); M=${1:?model lx|hf}; BUDGET=${2:?budget s}; CHECK=${3:--}
MM=${M%-b10}; BN=0; [ "$MM" = "$M" ] || BN=10
T=/mnt/raid/smarton/fasth3-c21u08; Q=$T/t2056; K=91b739f8f40b; B=$T/build-$K; W=$T/tree-d6bd9cd803a3
PY=$T/venv/bin; MP=$T/models/minimax-h3; DRV=$Q/job/drive2056.py; IN=$Q/in; O=$Q/out/$M
A=$T/models/lightx2v-h3-turbo; LEAFS=$T/cache/dit/minimax-h3
WARM=2      # warm rounds per arm (the driver's default), so 2 * WARM warm clips come before the first timed clip
FLOOR=205824 # MiB: 201 GiB
free() { df --output=avail -BM /mnt/raid | tail -n 1 | tr -dc 0-9; }
aiclk() { echo "T2056 aiclk $1 (MHz, lowest and highest chip): $(cat /sys/class/tenstorrent/*/tt_aiclk 2> /dev/null | sort -n | sed -n '1p;$p' | tr '\n' ' '), load $(cut -d' ' -f1-3 /proc/loadavg)"; }
case $MM in
  lx) CS=12; AD=$A/minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors
    ME="MINIMAX_H3_VIDEO_SHIFT=6.0 MINIMAX_H3_LORA_STRENGTH=1.0 MINIMAX_H3_LOWRES_STEPS=0" ;;
  hf) CS=20.5; AD=$A/minimax_h3_hyperflow_8step_v1.0.safetensors
    ME="MINIMAX_H3_LORA_STRENGTH=1.0 MINIMAX_H3_VIDEO_SHIFT=12.0 MINIMAX_H3_AUDIO_SHIFT=3.0 MINIMAX_H3_LOWRES_STEPS=0" ;;
  *) echo "T2056: model '$M' is not lx or hf"; exit 2 ;;
esac
{ [[ $BUDGET =~ ^[0-9]+$ ]] && [ "$BUDGET" -ge 150 ] && [ "$BUDGET" -le 570 ]; } || { echo "T2056: budget $BUDGET is outside 150..570"; exit 2; }
for f in $DRV $Q/job/fasth3_ab.py $W/COMMIT $W/pytest.ini $B/build_Release/lib $PY/python $IN/home.png $IN/prompt.txt \
    $AD $MP $LEAFS/text_encoder $T/home; do
  [ -e $f ] || { echo "T2056: missing $f"; exit 3; }
done
LEAF=transformer_resident_adaln_$(basename $AD .safetensors)
ls -d $LEAFS/${LEAF}_*/[!.]*/ > /dev/null 2>&1 || { echo "T2056: no weight cache leaf $LEAFS/${LEAF}_*"; exit 3; }
mkdir -p $Q/cwd $Q/tmp $O
{ [ ! -e $Q/cwd/ttnn ] && [ ! -e $Q/cwd/tt_metal ]; } || { echo "T2056: $Q/cwd holds a tree"; exit 3; }
JOB=${TT_DEVICE_MCP_JOB_TAG:-nojob}; JOB=${JOB%%-*}; SENT=${BROKER_JOB_TAG:-nosend}; DL=$((START + BUDGET - 30))
[ -z "${BROKER_JOB_DEADLINE:-}" ] || [ $((BROKER_JOB_DEADLINE - 30)) -ge $DL ] || DL=$((BROKER_JOB_DEADLINE - 30))
# the clean environment of the python call: nothing of the login shell reaches the model
E=(env -i PATH=$PY:/usr/local/bin:/usr/bin:/bin HOME=$T/home TMPDIR=$Q/tmp LANG=C.UTF-8
  LD_LIBRARY_PATH=$B/build_Release/lib TT_METAL_HOME=$B TT_METAL_KERNEL_PATH=$W PYTHONPATH=$Q/job:$W:$B/ttnn:$B/tools:$B
  PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TT_METAL_CACHE=$T/cache/jit TT_DIT_CACHE_DIR=$T/cache/dit
  MINIMAX_H3_MODEL_PATH=$MP MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1
  MINIMAX_H3_AUDIO_T_SHARD=0 TT_DIT_HOST_WEIGHT_CACHE=1 TT_METAL_OPERATION_TIMEOUT_SECONDS=60 H3_SOL_ATTN=0 $ME
  TT_DEVICE_MCP_JOB_TAG=${TT_DEVICE_MCP_JOB_TAG:-nojob} QUIET_SH=${QUIET_SH:-} QUIET_DIR=${QUIET_DIR:-} QUIET_TAG=${QUIET_TAG:-}
  T2056_MODEL=$MM T2056_BATCH=$BN T2056_CLIP_S=$CS T2056_ROOT=$O T2056_IN=$IN T2056_ADAPTER=$AD T2056_DEADLINE=$DL T2056_TAG=$JOB T2056_WARM=$WARM)
case " ${E[*]} " in *H3_VAE_TILE_OVERLAP*) echo "T2056: the overlap key is in the job's env: the driver sets it per clip"; exit 2 ;; esac
PYT="$PY/python -u -X faulthandler -m pytest -c $W/pytest.ini --rootdir=$W -p conftest -sv -p no:cacheprovider $DRV -k test_t2056"
if [ "$CHECK" = check ]; then
  cd $Q/cwd && exec "${E[@]}" $PYT --collect-only -q
fi
[ -e $O/complete ] && { echo "T2056 $M: complete already"; exit 0; }
[ -e $O/failed ] && { echo "T2056 $M: failed earlier ($(head -c 100 $O/failed | tr '\n' ' ')); remove $O/failed to send again"; exit 6; }
FREE=$(free)
[ "${FREE:-0}" -ge $FLOOR ] || { echo "T2056 $M: /mnt/raid has ${FREE:-?} MiB free, under $FLOOR (201 GiB): not started"; exit 75; }
trap 'touch $O/stop 2>/dev/null' TERM INT
rm -f $O/stop
# this job's rows are the ones after the $N0 rows the earlier sends left
N0=0; [ -e $O/rows.jsonl ] && N0=$(wc -l < $O/rows.jsonl)
count() { tail -n +$((N0 + 1)) $O/rows.jsonl 2> /dev/null | grep -c "$1"; }
clips() { ls $O | grep -c '^clip-.*\.mp4$'; }
left=$((DL - $(date +%s)))
[ $left -ge 120 ] || { echo "T2056 $M: not started with $left s left"; exit 7; }
echo "T2056 $M ($SENT, broker job $JOB): box $(hostname -s), tree $(cut -c1-12 $W/COMMIT), build $K, $left s, clips there $(clips) of 6, /mnt/raid free $FREE MiB, quiet ${QUIET_SH:+yes}, $(TZ=America/Los_Angeles date '+%H:%M:%S PST')"
aiclk before
GATED=0; MARKED=0; GATE=$((2 * WARM)); [ $BN = 0 ] || GATE=1
marks() { # the QUIET marks: the start mark after the warm clips, an end mark per timed clip row
  [ -n "${QUIET_SH:-}" ] || return 0
  if [ $GATED = 0 ] && [ "$(count '"kind": "warm"')" -ge $GATE ]; then QUIET_WAIT_S=0 timeout 8 bash $QUIET_SH gate && GATED=1; fi
  while [ $GATED = 1 ] && [ $MARKED -lt "$(count '"kind": "timed"')" ]; do bash $QUIET_SH mark end; MARKED=$((MARKED + 1)); done
  return 0
}
RUNLOG=$O/run-$M-$(TZ=America/Los_Angeles date +%m%d-%H%M%S).log
( cd $Q/cwd && exec timeout --foreground -k 10 $((left + 25)) "${E[@]}" $PYT --timeout=$((left + 20)) > $RUNLOG 2>&1 ) &
PID=$!
i=0
while kill -0 $PID 2> /dev/null; do # a line every 20 s: the broker reaps a job that is silent for 300 s
  sleep 5 &
  wait $!
  i=$((i + 1))
  marks
  [ $((i % 4)) -eq 0 ] || continue
  NOW=$(free)
  echo "hb $(($(date +%s) - START)) s load1 $(cut -d' ' -f1 /proc/loadavg) free $NOW MiB clip rows $(count '"row": "clip"'): $(tail -n 1 $RUNLOG 2> /dev/null | tr -d '\r' | cut -c1-110)"
  if [ "${NOW:-0}" -lt $FLOOR ] && [ ! -e $O/stop ]; then
    echo "T2056 $M: /mnt/raid has $NOW MiB free, under $FLOOR: the driver stops before its next clip"
    touch $O/stop
  fi
done
wait $PID; rc=$?
marks
grep -a -n -m 3 -E "Error|FAILED|Traceback|refus" $RUNLOG | cut -c1-300
grep -a "T2056 ROW" $RUNLOG | cut -c1-600 | head -n 30
echo "T2056 $M: rc $rc after $(($(date +%s) - START)) s, clip rows of this job $(count '"row": "clip"'), clips there $(clips) of 6, log $RUNLOG"
echo "T2056 $M: /mnt/raid free $FREE MiB at start, $(free) MiB at end; jit files newer than the start: $(find $T/cache/jit -type f -newermt "@$START" 2> /dev/null | wc -l)"
aiclk after
[ -e $O/complete ] && exit 0
tail -n 20 $RUNLOG | cut -c1-300
[ -e $O/failed ] && exit 6
[ $rc = 0 ] && exit 7
exit 6
