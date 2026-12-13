#!/bin/bash
# job1756.sh <tag> <budget 150..570> <man|woman>: one device job on yyz2-d30u08 (lane with no broker; the sender
# holds the box's shared lock), from task 1749's job1749.sh. ErosMax reference jobs as served (6 forwards), 10 s
# 1344x768, on the ltx-rt tip 3dba04a274bc: process 1 loads the served file v1t, process 2 the card's ref2va
# orthfix file, both with the same plan from the same noise: the no-sound reference clip and voices A and B at
# seeds 42-44. A process that does not fit is left for the next job (exit 7). Beside each process a sampler
# writes its resident memory every 15 s (rss.log) for the load-cost lines of the hand-over note.
# Exit: 0 both processes done, 7 send again, 75 not now, 2-6 refused or failed.
set -uo pipefail
TAG=${1:?tag}; BUDGET=${2:?budget}; PIC=${3:?man or woman}
T=/mnt/raid/smarton/fasth3-d30u08; Q=$T/t1756; B=$T/build-a29b7b89691c; W=$Q/tree-3dba04a274bc; DRV=$Q/drive1756.py; IN=$Q/in-$PIC
XFILE=$T/models/v1/v1t.safetensors; CARD=$T/models/card/10Eros_Max_8stepTurbo_v1.0_ref2va_orthfix.safetensors
CARDSHA=de05ba910c5c360f0d5a0f51c6130dcde3c48ba76a64ccf04e2f61446a8b9c3b; KEEP=default
PLAN=wanc-s42,anc-s42,anc-s43,anc-s44,va-s42,va-s43,va-s44,vb-s42,vb-s43,vb-s44
START=$(date +%s)
[ "$(hostname -s)" = bh-glx-803-d30u08 ] || { echo "job1756: not yyz2-d30u08"; exit 2; }
{ [ "$BUDGET" -ge 150 ] && [ "$BUDGET" -le 570 ]; } || { echo "job1756: budget 150..570"; exit 2; }
case $TAG in *[!A-Za-z0-9_-]*) echo "job1756: tag chars"; exit 2 ;; esac
case $PIC in man|woman) ;; *) echo "job1756: man or woman"; exit 2 ;; esac
[ -e $T/READY ] && [ ! -e $T/HOLD ] && [ ! -e $T/NOT-USABLE ] || { echo "job1756: no READY, or HOLD or NOT-USABLE"; exit 75; }
for f in $DRV $W/COMMIT $W/pytest.ini $B/build_Release/lib $IN/first.jpg $IN/last.jpg $IN/prompt.txt $IN/voiceA-ref.wav \
    $IN/voiceB-ref.wav $IN/voiceA-2nd.wav $T/models/minimax-h3/transformer_ref $XFILE $CARD $T/models/lightx2v-h3-turbo $T/venv/bin/python; do
  [ -e $f ] || { echo "job1756: missing $f"; exit 3; }
done
[ "$(cut -c1-12 $W/COMMIT)" = "${W##*tree-}" ] || { echo "job1756: $W/COMMIT is not ${W##*tree-}"; exit 3; }
grep -q "^$CARDSHA " $T/t1749/card.sha256 2> /dev/null || { echo "job1756: the card's file is not checked (card.sha256)"; exit 3; }
{ grep -q "only card 0 \[\] only ours 2 \['adaln_basis', 'adaln_mean'\]" $T/t1749/card.hdr 2> /dev/null && grep -q "^dtype or shape differs 0 \[\]" $T/t1749/card.hdr; } || { echo "job1756: the card's header does not fit v1t's (card.hdr)"; exit 3; }
mkdir -p $T/jobs $Q/cwd $Q/out $T/tmp/job $T/cache/jit $T/cache/dit $T/home
exec 9> $T/job.lock; flock -n 9 || { echo "job1756: another job holds job.lock"; exit 75; }
N=$(ls /dev/tenstorrent 2> /dev/null | grep -c '^[0-9]'); [ "$N" = 32 ] || { echo "job1756 CHIPS: $N of 32; nothing opened"; exit 4; }
holders() { local d p; for d in /proc/[0-9]*; do p=${d#/proc/}; [ "$p" != $$ ] || continue; ls -l $d/fd 2> /dev/null | grep -q /dev/tenstorrent && echo "open $p $(tr '\0' ' ' < $d/cmdline 2> /dev/null | cut -c1-100)"; done; return 0; }
H=$(holders); [ -z "$H" ] || { echo "job1756: chips held: $H" | head -n 4; exit 75; }
DL=$((START + BUDGET - 30)); CUR=
PYT="$T/venv/bin/python -u -m pytest -c $W/pytest.ini --rootdir=$W -p conftest -sv -p no:cacheprovider $DRV -k test_t1707"
STOP=0; trap 'STOP=1; [ -n "$CUR" ] && touch $CUR/stop' TERM INT HUP; trap ':' PIPE
sampler() {  # <out file>: resident memory of the process that holds a chip open, and the host's memory lines
  local d p=
  while :; do
    if [ -z "$p" ] || ! ls -l /proc/$p/fd 2> /dev/null | grep -q /dev/tenstorrent; then
      p=; for d in /proc/[0-9]*; do ls -l $d/fd 2> /dev/null | grep -q /dev/tenstorrent && { p=${d#/proc/}; break; }; done
    fi
    [ -n "$p" ] && echo "$(date +%s) pid $p $(grep -E '^(VmRSS|VmHWM|RssAnon|RssFile|RssShmem):' /proc/$p/status 2> /dev/null | tr -s ' \t' ' ' | tr '\n' ' ')"
    echo "$(date +%s) host $(grep -E '^(MemTotal|MemAvailable|Cached|Shmem|HugePages_Total|HugePages_Free):' /proc/meminfo | tr -s ' \t' ' ' | tr '\n' ' ')"
    sleep 15 9>&-
  done >> $1
}
run_proc() {  # <name> <least seconds left> <transformer file>
  local n=$1 min=$2 xf=$3 O=$Q/out/$1 left rc PID SP
  [ -e $O/done ] && { echo "proc $n: done before this job"; return 0; }
  left=$((DL - $(date +%s)))
  [ $left -ge $min ] || { echo "proc $n: $left s left, under $min s: next job"; return 7; }
  [ -e $O ] && mv $O $O-part-$(date +%s)
  mkdir -p $O; CUR=$O
  sampler $O/rss.log 9>&- & SP=$!
  ( cd $Q/cwd && env -i PATH=$T/venv/bin:/usr/local/bin:/usr/bin:/bin HOME=$T/home TMPDIR=$T/tmp/job LANG=C.UTF-8 \
    LD_LIBRARY_PATH=$B/build_Release/lib TT_METAL_HOME=$B TT_METAL_KERNEL_PATH=$W PYTHONPATH=$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 \
    HF_HUB_OFFLINE=1 TT_METAL_CACHE=$T/cache/jit TT_DIT_CACHE_DIR=$T/cache/dit \
    MINIMAX_H3_MODEL_PATH=$T/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 \
    T1707_SERVE=1 T1717_WARM=77824:anc,79872:anc T1744_KEEP=$KEEP \
    T1707_XFILE=$xf T1707_FORWARDS=6 H3_TRANSFORMER_FILE=$xf H3_TRANSFORMER_LAYOUT=comfy_pruned \
    MINIMAX_H3_QKV_MM_FIDELITY=hifi2 MINIMAX_H3_AGMM_MODE=balanced MINIMAX_H3_FF_UP_MM_FIDELITY=lofi MINIMAX_H3_SDPA_MM_FIDELITY=lofi \
    H3_VAE_TILE_OVERLAP=32 H3_SOL_ATTN=0 MINIMAX_H3_LOWRES_STEPS=0 MINIMAX_H3_PROMPT_KEYFRAMES=1 \
    T1707_ROOT=$Q T1707_OUT=$O T1707_DEADLINE=$DL T1707_LABEL=$n T1707_MODE=ref T1707_PLAN=$PLAN \
    T1707_FIRST=$IN/first.jpg T1707_LAST=$IN/last.jpg T1707_PROMPT=$IN/prompt.txt T1707_ADAPTERS=$T/models/lightx2v-h3-turbo \
    T1735_VA=$IN/voiceA-ref.wav T1735_VB=$IN/voiceB-ref.wav T1735_VW=$IN/voiceA-2nd.wav \
    T1707_BUILD=1 T1707_STOP=$O/stop T1707_JOB=$TAG T1707_SHA=$(cat $W/COMMIT) \
    nice -n 5 timeout --foreground -k 10 $((left + 25)) $PYT --timeout=$((left + 20)) > $O/run.log 2>&1 ) &
  PID=$!; wait $PID; rc=$?
  [ $STOP = 1 ] && { wait $PID; rc=$?; }
  kill $SP 2> /dev/null; wait $SP 2> /dev/null
  echo "proc $n (keep $KEEP): pytest rc $rc, $(grep -c . $O/results.jsonl 2> /dev/null || echo 0) rows, clips $(ls $O/clips 2> /dev/null | grep -c mp4), done=$([ -e $O/done ] && echo yes || echo no), $(($(date +%s) - START)) s into the job, load1 $(cut -d' ' -f1 /proc/loadavg)"
  [ -e $O/done ] && return 0
  echo "proc $n first error lines:"; grep -n -m 3 -E "Error|FAILED|Traceback|refus" $O/run.log | cut -c1-300
  echo "proc $n last 20 log lines:"; tail -n 20 $O/run.log | cut -c1-300
  { [ $rc = 0 ] || [ $rc = 124 ] || [ -e $O/stopped ] || [ $STOP = 1 ]; } && return 7
  return 6
}
R=0
run_proc $PIC-v1t 300 $XFILE || R=$?
[ $R = 0 ] && [ $STOP = 0 ] && { run_proc $PIC-card 235 $CARD || R=$?; }
echo "job1756 $TAG end rc $R after $(($(date +%s) - START)) s, load1 $(cut -d' ' -f1 /proc/loadavg)"
exit $R
