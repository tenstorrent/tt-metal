#!/bin/bash
# Task 1744, box side (yyz2-d30u08), one model's pair as a direct run under the caller's `ttp lock yyz2-d30u08`:
#   job1744.sh <tag> <budget s 150..570> <lx|eros> [warm rungs] [plan]
# Arm a: the tree's default (audio encoder kept beside the kept VAE). Arm b: keep_audio_encoder=False. One process
# per arm, the same order in both: load, the rungs bound and their traces captured with a request WITHOUT sound
# (so the traces exist before the encoder is ever loaded, as in serving), then soundtrack 1, soundtrack 2,
# soundtrack 1 again at seed 42. An arm is done when its whole plan ran in one process (out/<model>-<arm>/done);
# a partial arm is moved aside and run again from the start. No reset, no chip write, no sudo.
# Exit 0 both arms done, 7 send again, 6 failed, 3 file missing, 4 chips, 75 busy, 2 usage.
set -uo pipefail
TAG=${1:?tag}; BUDGET=${2:?budget}; M=${3:?lx or eros}; WARM=${4:-77824:anc,79872:anc}; PLAN=${5:-va-s42,vb-s42,va-s42}
T=/mnt/raid/smarton/fasth3-d30u08; Q=$T/t1744; B=$T/build-a29b7b89691c; W=$Q/tree-f262f850d736; DRV=$Q/drive1744.py
PICS=$T/in/t1663; VA=$T/t1707/in/ref-a5.wav; VB=$T/t1707/in/ref-a8.wav; XFILE=$T/models/v1/v1t.safetensors
START=$(date +%s); ARM_MIN=${T1744_ARM_MIN:-210}
[ "$(hostname -s)" = bh-glx-803-d30u08 ] || { echo "job1744: not yyz2-d30u08"; exit 2; }
{ [ "$BUDGET" -ge 150 ] && [ "$BUDGET" -le 570 ]; } || { echo "budget 150..570"; exit 2; }
{ [ "$M" = lx ] || [ "$M" = eros ]; } || { echo "model lx or eros"; exit 2; }
case $TAG in *[!A-Za-z0-9_-]*) echo "tag chars"; exit 2 ;; esac
case $PLAN in *[!a-z0-9,-]*) echo "plan chars"; exit 2 ;; esac
case $WARM in *[!a-z0-9,:]*) echo "warm chars"; exit 2 ;; esac
[ -e $T/READY ] && [ ! -e $T/HOLD ] && [ ! -e $T/NOT-USABLE ] || { echo "no READY, or HOLD or NOT-USABLE"; exit 75; }
for f in $DRV $W/COMMIT $W/pytest.ini $B/build_Release/lib $PICS/first.jpg $PICS/last.jpg $PICS/prompt.txt $VA $VB \
    $T/models/minimax-h3/transformer_ref $XFILE $T/models/lightx2v-h3-turbo $T/venv/bin/python; do
  [ -e $f ] || { echo "job1744: missing $f"; exit 3; }
done
[ "$(cut -c1-12 $W/COMMIT)" = f262f850d736 ] || { echo "tree"; exit 3; }
mkdir -p $T/jobs $Q/cwd $Q/out $T/tmp/job $T/cache/jit $T/cache/dit $T/home
exec 9> $T/job.lock; flock -n 9 || { echo "job1744: another job holds job.lock"; exit 75; }
N=$(ls /dev/tenstorrent 2> /dev/null | grep -c '^[0-9]'); [ "$N" = 32 ] || { echo "CHIPS: $N of 32; nothing opened"; exit 4; }
holders() { local d p; for d in /proc/[0-9]*; do p=${d#/proc/}; [ "$p" != $$ ] || continue; ls -l $d/fd 2> /dev/null | grep -q /dev/tenstorrent && echo "open $p $(tr '\0' ' ' < $d/cmdline | cut -c1-100)"; done; return 0; }
H=$(holders); [ -z "$H" ] || { echo "chips held: $H" | head -n 4; exit 75; }
DL=$((START + BUDGET - 30)); CUR=
PYT="$T/venv/bin/python -u -m pytest -c $W/pytest.ini --rootdir=$W -p conftest -sv -p no:cacheprovider $DRV -k test_t1707"
EXTRA=
[ $M = eros ] && EXTRA="T1707_XFILE=$XFILE T1707_FORWARDS=6 H3_TRANSFORMER_FILE=$XFILE H3_TRANSFORMER_LAYOUT=comfy_pruned
  MINIMAX_H3_QKV_MM_FIDELITY=hifi2 MINIMAX_H3_AGMM_MODE=balanced MINIMAX_H3_FF_UP_MM_FIDELITY=lofi MINIMAX_H3_SDPA_MM_FIDELITY=lofi
  H3_VAE_TILE_OVERLAP=32 H3_SOL_ATTN=0 MINIMAX_H3_LOWRES_STEPS=0 MINIMAX_H3_PROMPT_KEYFRAMES=1"
echo "job1744 $TAG: model $M warm $WARM plan $PLAN, tree $(cut -c1-12 $W/COMMIT), build $(basename $B), $((DL - START)) s, load1 $(cut -d' ' -f1 /proc/loadavg), $(TZ=America/Los_Angeles date '+%H:%M:%S PST')"
STOP=0; trap 'STOP=1; [ -n "$CUR" ] && touch $CUR/stop' TERM INT HUP; trap ':' PIPE

run_arm() {  # <arm letter> <default|off>
  local a=$1 keep=$2 O=$Q/out/$M-$1 left rc PID
  [ -e $O/done ] && { echo "arm $a: done before this job"; return 0; }
  left=$((DL - $(date +%s)))
  [ $left -ge $ARM_MIN ] || { echo "arm $a: $left s left, under $ARM_MIN s: next job"; return 7; }
  [ -e $O ] && mv $O $O-part-$(date +%s)
  mkdir -p $O; CUR=$O
  ( cd $Q/cwd && env -i PATH=$T/venv/bin:/usr/local/bin:/usr/bin:/bin HOME=$T/home TMPDIR=$T/tmp/job LANG=C.UTF-8 \
    LD_LIBRARY_PATH=$B/build_Release/lib TT_METAL_HOME=$B TT_METAL_KERNEL_PATH=$W PYTHONPATH=$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 \
    HF_HUB_OFFLINE=1 TT_METAL_CACHE=$T/cache/jit TT_DIT_CACHE_DIR=$T/cache/dit \
    MINIMAX_H3_MODEL_PATH=$T/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 \
    T1707_SERVE=1 T1717_WARM=$WARM $EXTRA T1744_KEEP=$keep \
    T1707_ROOT=$Q T1707_OUT=$O T1707_DEADLINE=$DL T1707_LABEL=$M-$a T1707_MODE=ref T1707_PLAN=$PLAN \
    T1707_FIRST=$PICS/first.jpg T1707_LAST=$PICS/last.jpg T1707_PROMPT=$PICS/prompt.txt T1707_ADAPTERS=$T/models/lightx2v-h3-turbo \
    T1735_VA=$VA T1735_VB=$VB \
    T1707_BUILD=1 T1707_STOP=$O/stop T1707_JOB=$TAG T1707_SHA=$(cat $W/COMMIT) \
    nice -n 5 timeout --foreground -k 10 $((left + 25)) $PYT --timeout=$((left + 20)) > $O/run.log 2>&1 ) &
  PID=$!; wait $PID; rc=$?
  [ $STOP = 1 ] && { wait $PID; rc=$?; }
  echo "arm $a (keep $keep): pytest rc $rc, $(grep -c . $O/results.jsonl 2> /dev/null || echo 0) rows, clips $(ls $O/clips 2> /dev/null | grep -c mp4), done=$([ -e $O/done ] && echo yes || echo no), $(($(date +%s) - START)) s into the job, load1 $(cut -d' ' -f1 /proc/loadavg)"
  [ -e $O/done ] && return 0
  echo "arm $a first error lines:"; grep -n -m 3 -E "Error|FAILED|Traceback|refus" $O/run.log | cut -c1-300
  echo "arm $a last 20 log lines:"; tail -n 20 $O/run.log | cut -c1-300
  { [ $rc = 0 ] || [ $rc = 124 ] || [ -e $O/stopped ] || [ $STOP = 1 ]; } && return 7
  return 6
}

R=0
run_arm a default || R=$?
[ $R = 0 ] && [ $STOP = 0 ] && { run_arm b off || R=$?; }
if [ $R = 0 ] && [ -e $Q/out/$M-a/done ] && [ -e $Q/out/$M-b/done ]; then
  for a in a b; do
    O=$Q/out/$M-$a
    echo "ARM $M-$a: load-cache MiniMaxH3AudioEncoder lines $(grep -c 'load-cache MiniMaxH3AudioEncoder' $O/run.log), run logs $(ls $O | grep -c '^run')"
    ( cd $O && sha256sum clips/*.mp4 wav/*.npy | awk '{print "  " substr($1,1,16) " " $2}' )
  done
  eq=0; n=0
  for f in $(cd $Q/out/$M-a && ls clips/*.mp4 wav/*.npy); do
    n=$((n + 1)); cmp -s $Q/out/$M-a/$f $Q/out/$M-b/$f && eq=$((eq + 1)) || echo "  DIFFERS: $f"
  done
  echo "BYTES $M: $eq of $n files equal between arm a and arm b"
fi
echo "job1744 $TAG end rc $R after $(($(date +%s) - START)) s, load1 $(cut -d' ' -f1 /proc/loadavg)"
exit $R
