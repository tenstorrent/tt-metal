#!/bin/bash
# Task 1735, box side (yyz2-d35u02), one ErosMax job as a direct run under the caller's `ttp lock yyz2-d35u02`:
#   job1735d.sh <tag> <budget s 150..570> <label> <ref|fl> <plan>
# Same env as run1735e.sh (blx04); paths of the lane folder. No reset, no chip write, no sudo. Exit 0 whole plan done,
# 7 send again (clips done stay), 6 failed, 3 file missing, 75 busy, 2 usage.
set -uo pipefail
TAG=${1:?tag}; BUDGET=${2:?budget}; L=${3:?label}; MODE=${4:?ref or fl}; PLAN=${5:?plan}
T=/mnt/raid/smarton/fasth3-d35u02; Q=$T/t1735; B=$T/build-7521c0d87053; W=$T/tree-a03c58046a92; DRV=$Q/drive1735e.py
S=$Q/set; PICS=${T1735_PICS:-$S}; XFILE=$T/models/v1/v1t.safetensors; START=$(date +%s)
[ "$(hostname -s)" = bh-glx-803-d35u02 ] || { echo "job1735d: not yyz2-d35u02"; exit 2; }
{ [ "$BUDGET" -ge 150 ] && [ "$BUDGET" -le 570 ]; } || { echo "budget 150..570"; exit 2; }
{ [ "$MODE" = ref ] || [ "$MODE" = fl ]; } || { echo "mode"; exit 2; }
case $TAG$L in *[!A-Za-z0-9_-]*) echo "tag/label chars"; exit 2 ;; esac
case $PLAN in *[!a-z0-9,-]*) echo "plan chars"; exit 2 ;; esac
[ ! -e $T/HOLD ] && [ ! -e $T/NOT-USABLE ] || { echo "HOLD or NOT-USABLE"; exit 75; }
for f in $DRV $W/COMMIT $W/pytest.ini $B/build_Release/lib $PICS/first.jpg $PICS/last.jpg $PICS/prompt.txt $S/voiceA-ref.wav $S/voiceB-ref.wav \
    $S/voiceA-2nd.wav $T/models/minimax-h3/transformer_ref $XFILE $T/models/lightx2v-h3-turbo $Q/unset.inc $T/venv/bin/python; do
  [ -e $f ] || { echo "job1735d: missing $f"; exit 3; }
done
[ "$(cat $W/COMMIT | cut -c1-12)" = a03c58046a92 ] || { echo "tree"; exit 3; }
mkdir -p $T/jobs/$TAG $Q/cwd $Q/out/$L $T/tmp/job $T/cache/jit $T/cache/dit $T/home
exec 9> $T/job.lock; flock -n 9 || { echo "job1735d: another job holds job.lock"; exit 75; }
N=$(ls /dev/tenstorrent 2> /dev/null | grep -c '^[0-9]'); [ "$N" = 32 ] || { echo "CHIPS: $N of 32; nothing opened"; exit 4; }
holders() { local d p; for d in /proc/[0-9]*; do p=${d#/proc/}; [ "$p" != $$ ] || continue; ls -l $d/fd 2> /dev/null | grep -q /dev/tenstorrent && echo "open $p $(tr '\0' ' ' < $d/cmdline | cut -c1-100)"; done; return 0; }
H=$(holders); [ -z "$H" ] || { echo "chips held: $H" | head -n 4; exit 75; }
O=$Q/out/$L; DL=$((START + BUDGET - 30)); left=$((DL - $(date +%s))); rm -f $O/stop
PYT="$T/venv/bin/python -u -m pytest -c $W/pytest.ini --rootdir=$W -p conftest -sv -p no:cacheprovider $DRV -k test_t1707"
RUNLOG=$O/run-$(TZ=America/Los_Angeles date +%m%d-%H%M%S).log
echo "job1735d $TAG: label $L mode $MODE plan $PLAN, $left s, load1 $(cut -d' ' -f1 /proc/loadavg), $(TZ=America/Los_Angeles date '+%H:%M:%S PST')"
STOP=0; trap 'STOP=1; touch $O/stop' TERM INT HUP; trap ':' PIPE
WARM=; [ $MODE = ref ] && WARM=77824:anc,79872:vw
( cd $Q/cwd && env -i PATH=$T/venv/bin:/usr/local/bin:/usr/bin:/bin HOME=$T/home TMPDIR=$T/tmp/job LANG=C.UTF-8 \
  LD_LIBRARY_PATH=$B/build_Release/lib TT_METAL_HOME=$B TT_METAL_KERNEL_PATH=$W PYTHONPATH=$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 \
  HF_HUB_OFFLINE=1 TT_METAL_CACHE=$T/cache/jit TT_DIT_CACHE_DIR=$T/cache/dit \
  MINIMAX_H3_MODEL_PATH=$T/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 \
  T1707_SERVE=1 T1707_XFILE=$XFILE T1707_FORWARDS=6 H3_TRANSFORMER_FILE=$XFILE H3_TRANSFORMER_LAYOUT=comfy_pruned \
  MINIMAX_H3_QKV_MM_FIDELITY=hifi2 MINIMAX_H3_AGMM_MODE=balanced MINIMAX_H3_FF_UP_MM_FIDELITY=lofi MINIMAX_H3_SDPA_MM_FIDELITY=lofi \
  H3_VAE_TILE_OVERLAP=32 H3_SOL_ATTN=0 MINIMAX_H3_LOWRES_STEPS=0 MINIMAX_H3_PROMPT_KEYFRAMES=1 T1717_WARM=$WARM \
  T1707_ROOT=$Q T1707_OUT=$O T1707_DEADLINE=$DL T1707_LABEL=$L T1707_MODE=$MODE T1707_PLAN=$PLAN \
  T1707_FIRST=$PICS/first.jpg T1707_LAST=$PICS/last.jpg T1707_PROMPT=${T1735_PROMPT:-$PICS/prompt.txt} T1707_ADAPTERS=$T/models/lightx2v-h3-turbo \
  T1735_VA=$S/voiceA-ref.wav T1735_VB=$S/voiceB-ref.wav T1735_VW=$S/voiceA-2nd.wav \
  T1707_BUILD=1 T1707_STOP=$O/stop T1707_JOB=$TAG T1707_SHA=$(cat $W/COMMIT) \
  nice -n 5 timeout --foreground -k 10 $((left + 25)) $PYT --timeout=$((left + 20)) > $RUNLOG 2>&1 ) &
PID=$!; wait $PID; rc=$?
[ $STOP = 1 ] && { wait $PID; rc=$?; }
echo "job1735d $L: pytest rc $rc, $(grep -c . $O/results.jsonl 2>/dev/null || echo 0) rows, clips $(ls $O/clips 2>/dev/null | grep -c mp4), done=$([ -e $O/done ] && echo yes || echo no), log $RUNLOG"
grep -n -m 3 -E "Error|FAILED|Traceback|refus" $RUNLOG | cut -c1-300; tail -n 15 $RUNLOG | cut -c1-300
echo "job1735d end after $(($(date +%s) - START)) s, load1 $(cut -d' ' -f1 /proc/loadavg)"
[ -e $O/done ] && exit 0
{ [ $rc = 0 ] || [ $rc = 124 ] || [ -e $O/stopped ]; } && exit 7
exit 6
