#!/bin/bash
# job1785.sh <tag> <budget 150..570> <lx|hf>
# Runs on yyz2-d30u08 under the lane's job.lock: one cell of task 1785 (message id 5433) on the ltx-rt tip b5fe2096ada7
# (its Python tree on build a29b7b89691c), from task 1761's jobda1761.sh. First + last hedgehog pictures (ex4), the
# task's own prompt, seeds 42-44, 243 frames at 1344x768. Two processes, one model load each:
#   lx: lx-vid-ref  LightX2V ref2va, the pictures anchored first and last plus a video clip (73 frames of FastH3's own
#                   clip va-s42.mp4 of task 1761, with its sound) as reference: two warm clips, then seeds 42-44
#       lx-vid-fl   the plain first + last twin (t2va, adapter v1.3): two warm clips, then seeds 42-44
#   hf: hf-va-ref   HyperFlow ref2va (8 forwards, shifts 12/3, fsdp on, as served), the pictures anchored plus voice A
#       hf-va-fl    the plain first + last twin (HyperFlow t2va, 8 forwards, shifts 12/3)
# Every timed clip also leaves raw/<name>/frames.yuv (the frames as the pipeline returned them). A finished process is
# skipped on a resend; a partial one goes on in place (the driver skips the timed clips it finds rendered).
# Exit: 0 done, 7 send again, 6 failed, 3 a file is missing, 4 chips, 75 busy, 2 usage.
set -uo pipefail
TAG=${1:?tag}; BUDGET=${2:?budget}; M=${3:?lx or hf}
T=/mnt/raid/smarton/fasth3-d30u08; Q=$T/t1785; B=$T/build-a29b7b89691c; DRV=$T/in/t1785/drive1785.py
W=$T/tree-b5fe2096ada7; FR=$T/in/frames; VA=$T/t1749/in/voiceA-ref.wav; VID=$T/t1761da/out/lx-v3-ref/clips/va-s42.mp4
PR=$T/in/t1785/prompt.txt
case $M in lx|hf) ;; *) echo "model: lx or hf"; exit 2 ;; esac
START=$(date +%s)
[ "$(hostname -s)" = bh-glx-803-d30u08 ] || { echo "job1785: not yyz2-d30u08"; exit 2; }
{ [ "$BUDGET" -ge 150 ] && [ "$BUDGET" -le 570 ]; } || { echo "budget 150..570"; exit 2; }
case $TAG in *[!A-Za-z0-9_-]*) echo "tag chars"; exit 2 ;; esac
[ -e $T/READY ] && [ ! -e $T/HOLD ] && [ ! -e $T/NOT-USABLE ] || { echo "no READY, or HOLD or NOT-USABLE"; exit 75; }
for f in $DRV $W/COMMIT $W/pytest.ini $B/build_Release/lib $FR/ex4-first.png $FR/ex4-last.png $PR $VA $VID \
    $T/models/minimax-h3/transformer_ref $T/models/lightx2v-h3-turbo $T/venv/bin/python; do
  [ -e $f ] || { echo "job1785: missing $f"; exit 3; }
done
[ "$(cut -c1-12 $W/COMMIT)" = "${W##*tree-}" ] || { echo "job1785: $W/COMMIT is not ${W##*tree-}"; exit 3; }
mkdir -p $T/jobs $Q/cwd $Q/out $T/tmp/job $T/cache/jit $T/cache/dit $T/home
exec 9> $T/job.lock; flock -n 9 || { echo "job1785: another job holds job.lock"; exit 75; }
N=$(ls /dev/tenstorrent 2> /dev/null | grep -c '^[0-9]'); [ "$N" = 32 ] || { echo "CHIPS: $N of 32; nothing opened"; exit 4; }
holders() { local d p; for d in /proc/[0-9]*; do p=${d#/proc/}; [ "$p" != $$ ] || continue; ls -l $d/fd 2> /dev/null | grep -q /dev/tenstorrent && echo "open $p $(tr '\0' ' ' < $d/cmdline | cut -c1-100)"; done; return 0; }
H=$(holders); [ -z "$H" ] || { echo "chips held: $H" | head -n 4; exit 75; }
DL=$((START + BUDGET - 30)); CUR=
PYT="$T/venv/bin/python -u -m pytest -c $W/pytest.ini --rootdir=$W -p conftest -sv -p no:cacheprovider $DRV -k test_t1707"
STOP=0; trap 'STOP=1; [ -n "$CUR" ] && touch $CUR/stop' TERM INT HUP; trap ':' PIPE
echo "job1785 $TAG: $M, tree $(cat $W/COMMIT), load1 $(cut -d' ' -f1 /proc/loadavg)"

run_proc() {  # <name> <ref|fl> <least seconds left> <plan>
  local n=$1 mode=$2 min=$3 plan=$4 O=$Q/out/$1 left rc PID extra=
  [ -e $O/done ] && { echo "proc $n: done before this job"; return 0; }
  left=$((DL - $(date +%s)))
  [ $left -ge $min ] || { echo "proc $n: $left s left, under $min s: next job"; return 7; }
  mkdir -p $O; CUR=$O; rm -f $O/stop
  [ -e $O/run.log ] && mv $O/run.log $O/run-$(date +%s).log
  if [ $M = hf ]; then
    extra="T1785_MODEL=hf T1707_FORWARDS=8 T1707_AUDIO_EAGER=1 MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0"
    [ $mode = ref ] && extra="$extra MINIMAX_H3_DIT_FSDP=1"
  else
    extra="T1785_MODEL=lx T1785_VID=$VID T1785_VID_FROM=18 T1785_VID_FRAMES=73"
  fi
  ( cd $Q/cwd && env -i PATH=$T/venv/bin:/usr/local/bin:/usr/bin:/bin HOME=$T/home TMPDIR=$T/tmp/job LANG=C.UTF-8 \
    LD_LIBRARY_PATH=$B/build_Release/lib TT_METAL_HOME=$B TT_METAL_KERNEL_PATH=$W PYTHONPATH=$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 \
    HF_HUB_OFFLINE=1 TT_METAL_CACHE=$T/cache/jit TT_DIT_CACHE_DIR=$T/cache/dit \
    MINIMAX_H3_MODEL_PATH=$T/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 \
    T1707_SERVE=1 T1717_WARM= T1755_RUNG=0 $extra T1744_KEEP=default T1785_RAW=1 \
    T1707_ROOT=$Q T1707_OUT=$O T1707_DEADLINE=$DL T1707_LABEL=$n T1707_MODE=$mode T1707_PLAN=$plan \
    T1707_FIRST=$FR/ex4-first.png T1707_LAST=$FR/ex4-last.png T1707_PROMPT=$PR T1707_ADAPTERS=$T/models/lightx2v-h3-turbo \
    T1735_VA=$VA T1735_VB=$VA T1735_VW=$VA \
    T1707_BUILD=1 T1707_STOP=$O/stop T1707_JOB=$TAG T1707_SHA=$(cat $W/COMMIT) \
    nice -n 5 timeout --foreground -k 10 $((left + 25)) $PYT --timeout=$((left + 20)) > $O/run.log 2>&1 ) &
  PID=$!; wait $PID; rc=$?
  [ $STOP = 1 ] && { wait $PID; rc=$?; }
  echo "proc $n: pytest rc $rc, $(grep -c . $O/results.jsonl 2> /dev/null || echo 0) rows, clips $(ls $O/clips 2> /dev/null | grep -c mp4), done=$([ -e $O/done ] && echo yes || echo no), $(($(date +%s) - START)) s into the job, load1 $(cut -d' ' -f1 /proc/loadavg)"
  [ -e $O/done ] && return 0
  echo "proc $n first error lines:"; grep -n -m 3 -E "Error|FAILED|Traceback|refus" $O/run.log | cut -c1-300
  echo "proc $n last 20 log lines:"; tail -n 20 $O/run.log | cut -c1-300
  { [ $rc = 0 ] || [ $rc = 124 ] || [ -e $O/stopped ] || [ $STOP = 1 ]; } && return 7
  return 6
}

if [ $M = lx ]; then
  A=lx-vid; REFPLAN=wvid-s42,wvid-s42,vid-s42,vid-s43,vid-s44
else
  A=hf-va; REFPLAN=wva-s42,wva-s42,va-s42,va-s43,va-s44
fi
FLPLAN=wfl-s42,wfl-s42,fl-s42,fl-s43,fl-s44
R=0
run_proc $A-ref ref 300 $REFPLAN || R=$?
[ $R = 0 ] && [ $STOP = 0 ] && { run_proc $A-fl fl 300 $FLPLAN || R=$?; }
echo "job1785 $TAG end rc $R after $(($(date +%s) - START)) s, load1 $(cut -d' ' -f1 /proc/loadavg)"
exit $R
