#!/bin/bash
# job1749.sh <tag> <budget 150..570> <lx|eros|card> <tip|srv|off|cut4> [both|ref]
# Runs on yyz2-d30u08 under the lane's job.lock: task 1749's voice-overhead rows (message id 5191), from
# task 1744's job1744.sh. One job = up to two processes (the two routes are two models):
#   <m>-<arm>-ref  reference route: warm-up in serving's order with no sound (both sizes traced), one more no-sound
#                  clip, then per seed b = no sound, c = a soundtrack this process has not seen, d = c's again
#   <m>-<arm>-fl   plain first+last (row a), one warm clip first
# card: ErosMax with v1t, then with the card's reference file, three seeds, one voice, same noise.
# Trees: tip = ltx-rt b81e9c0ca24f, encoder kept by default; off = the same tree with keep_audio_encoder False;
# cut4 = task 1725's staged head 51525eaa9edc (read only). All on build a29b7b89691c.
# A finished process is skipped on a resend; a partial one is moved aside and run again from its start.
# Exit: 0 done, 7 send again, 6 failed, 3 a file is missing, 4 chips, 75 busy, 2 usage.
set -uo pipefail
TAG=${1:?tag}; BUDGET=${2:?budget}; M=${3:?lx, eros or card}; ARM=${4:?tip, srv, off or cut4}; PARTS=${5:-both}
T=/mnt/raid/smarton/fasth3-d30u08; Q=$T/t1749; B=$T/build-a29b7b89691c; DRV=$Q/drive1749.py; IN=$Q/in
XFILE=$T/models/v1/v1t.safetensors; CARD=$T/models/card/10Eros_Max_8stepTurbo_v1.0_ref2va_orthfix.safetensors
CARDSHA=de05ba910c5c360f0d5a0f51c6130dcde3c48ba76a64ccf04e2f61446a8b9c3b
case $ARM in
  srv) W=$Q/tree-54bc1bd94258; KEEP=default ;;  # the tree the fleet serves (msg 5191, read 01:50 PST 12-13)
  tip) W=$Q/tree-b81e9c0ca24f; KEEP=default ;;
  off) W=$Q/tree-b81e9c0ca24f; KEEP=off ;;
  cut4) W=$T/t1725/tree-51525eaa9edc; KEEP=default ;;
  *) echo "arm: tip, srv, off or cut4"; exit 2 ;;
esac
case $M in lx|eros|card) ;; *) echo "model: lx, eros or card"; exit 2 ;; esac
case $PARTS in both|ref) ;; *) echo "parts: both or ref"; exit 2 ;; esac
START=$(date +%s)
[ "$(hostname -s)" = bh-glx-803-d30u08 ] || { echo "job1749: not yyz2-d30u08"; exit 2; }
{ [ "$BUDGET" -ge 150 ] && [ "$BUDGET" -le 570 ]; } || { echo "budget 150..570"; exit 2; }
case $TAG in *[!A-Za-z0-9_-]*) echo "tag chars"; exit 2 ;; esac
[ -e $T/READY ] && [ ! -e $T/HOLD ] && [ ! -e $T/NOT-USABLE ] || { echo "no READY, or HOLD or NOT-USABLE"; exit 75; }
for f in $DRV $W/COMMIT $W/pytest.ini $B/build_Release/lib $IN/first.jpg $IN/last.jpg $IN/prompt.txt $IN/voiceA-ref.wav \
    $IN/voiceB-ref.wav $IN/voiceA-2nd.wav $T/models/minimax-h3/transformer_ref $XFILE $T/models/lightx2v-h3-turbo $T/venv/bin/python; do
  [ -e $f ] || { echo "job1749: missing $f"; exit 3; }
done
[ "$(cut -c1-12 $W/COMMIT)" = "${W##*tree-}" ] || { echo "job1749: $W/COMMIT is not ${W##*tree-}"; exit 3; }
if [ $M = card ]; then
  [ -e $CARD ] && grep -q "^$CARDSHA " $Q/card.sha256 2> /dev/null || { echo "job1749: the card's file is not checked (card.sha256)"; exit 3; }
  # Same layout as v1t, or v1t with only its two extra tensors that the converter drops (_DROPPED in convert_comfy_minimax_h3.py).
  [ "$(head -n 1 $Q/card.hdr 2> /dev/null)" = same ] || { grep -q "only card 0 \[\] only ours 2 \['adaln_basis', 'adaln_mean'\]" $Q/card.hdr 2> /dev/null && grep -q "^dtype or shape differs 0 \[\]" $Q/card.hdr; } || { echo "job1749: the card's header does not fit v1t's (card.hdr)"; exit 3; }
fi
mkdir -p $T/jobs $Q/cwd $Q/out $T/tmp/job $T/cache/jit $T/cache/dit $T/home
exec 9> $T/job.lock; flock -n 9 || { echo "job1749: another job holds job.lock"; exit 75; }
N=$(ls /dev/tenstorrent 2> /dev/null | grep -c '^[0-9]'); [ "$N" = 32 ] || { echo "CHIPS: $N of 32; nothing opened"; exit 4; }
holders() { local d p; for d in /proc/[0-9]*; do p=${d#/proc/}; [ "$p" != $$ ] || continue; ls -l $d/fd 2> /dev/null | grep -q /dev/tenstorrent && echo "open $p $(tr '\0' ' ' < $d/cmdline | cut -c1-100)"; done; return 0; }
H=$(holders); [ -z "$H" ] || { echo "chips held: $H" | head -n 4; exit 75; }
DL=$((START + BUDGET - 30)); CUR=
PYT="$T/venv/bin/python -u -m pytest -c $W/pytest.ini --rootdir=$W -p conftest -sv -p no:cacheprovider $DRV -k test_t1707"
STOP=0; trap 'STOP=1; [ -n "$CUR" ] && touch $CUR/stop' TERM INT HUP; trap ':' PIPE
echo "job1749 $TAG: $M $ARM $PARTS, tree $(cat $W/COMMIT), keep $KEEP, load1 $(cut -d' ' -f1 /proc/loadavg)"

run_proc() {  # <name> <ref|fl> <least seconds left> <plan> <transformer file or ->
  local n=$1 mode=$2 min=$3 plan=$4 xf=$5 O=$Q/out/$1 left rc PID warm= extra=
  [ -e $O/done ] && { echo "proc $n: done before this job"; return 0; }
  left=$((DL - $(date +%s)))
  [ $left -ge $min ] || { echo "proc $n: $left s left, under $min s: next job"; return 7; }
  [ -e $O ] && mv $O $O-part-$(date +%s)
  mkdir -p $O; CUR=$O
  [ $mode = ref ] && warm=77824:anc,79872:anc
  [ $xf != - ] && extra="T1707_XFILE=$xf T1707_FORWARDS=6 H3_TRANSFORMER_FILE=$xf H3_TRANSFORMER_LAYOUT=comfy_pruned
    MINIMAX_H3_QKV_MM_FIDELITY=hifi2 MINIMAX_H3_AGMM_MODE=balanced MINIMAX_H3_FF_UP_MM_FIDELITY=lofi MINIMAX_H3_SDPA_MM_FIDELITY=lofi
    H3_VAE_TILE_OVERLAP=32 H3_SOL_ATTN=0 MINIMAX_H3_LOWRES_STEPS=0 MINIMAX_H3_PROMPT_KEYFRAMES=1"
  ( cd $Q/cwd && env -i PATH=$T/venv/bin:/usr/local/bin:/usr/bin:/bin HOME=$T/home TMPDIR=$T/tmp/job LANG=C.UTF-8 \
    LD_LIBRARY_PATH=$B/build_Release/lib TT_METAL_HOME=$B TT_METAL_KERNEL_PATH=$W PYTHONPATH=$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 \
    HF_HUB_OFFLINE=1 TT_METAL_CACHE=$T/cache/jit TT_DIT_CACHE_DIR=$T/cache/dit \
    MINIMAX_H3_MODEL_PATH=$T/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 \
    T1707_SERVE=1 T1717_WARM=$warm $extra T1744_KEEP=$KEEP \
    T1707_ROOT=$Q T1707_OUT=$O T1707_DEADLINE=$DL T1707_LABEL=$n T1707_MODE=$mode T1707_PLAN=$plan \
    T1707_FIRST=$IN/first.jpg T1707_LAST=$IN/last.jpg T1707_PROMPT=$IN/prompt.txt T1707_ADAPTERS=$T/models/lightx2v-h3-turbo \
    T1735_VA=$IN/voiceA-ref.wav T1735_VB=$IN/voiceB-ref.wav T1735_VW=$IN/voiceA-2nd.wav \
    T1707_BUILD=1 T1707_STOP=$O/stop T1707_JOB=$TAG T1707_SHA=$(cat $W/COMMIT) \
    nice -n 5 timeout --foreground -k 10 $((left + 25)) $PYT --timeout=$((left + 20)) > $O/run.log 2>&1 ) &
  PID=$!; wait $PID; rc=$?
  [ $STOP = 1 ] && { wait $PID; rc=$?; }
  echo "proc $n (keep $KEEP): pytest rc $rc, $(grep -c . $O/results.jsonl 2> /dev/null || echo 0) rows, clips $(ls $O/clips 2> /dev/null | grep -c mp4), done=$([ -e $O/done ] && echo yes || echo no), $(($(date +%s) - START)) s into the job, load1 $(cut -d' ' -f1 /proc/loadavg)"
  [ -e $O/done ] && return 0
  echo "proc $n first error lines:"; grep -n -m 3 -E "Error|FAILED|Traceback|refus" $O/run.log | cut -c1-300
  echo "proc $n last 20 log lines:"; tail -n 20 $O/run.log | cut -c1-300
  { [ $rc = 0 ] || [ $rc = 124 ] || [ -e $O/stopped ] || [ $STOP = 1 ]; } && return 7
  return 6
}

REFPLAN=wanc-s42,anc-s42,va-s42,va-s42,anc-s43,vb-s43,vb-s43,anc-s44,vw-s44,vw-s44
# The served tree's warmup has no rungs argument: its w clips are the warm-up, one without sound (77824 rows) and
# one with sound (79872 rows, seed 44's recording, forgotten again before seed 44's c with the n flag).
[ $ARM = srv ] && REFPLAN=wanc-s42,wvw-s41,anc-s42,va-s42,va-s42,anc-s43,vb-s43,vb-s43,anc-s44,nvw-s44,vw-s44
FLPLAN=wfl-s42,fl-s42,fl-s43,fl-s44
R=0
case $M in
  lx) run_proc lx-$ARM-ref ref 290 $REFPLAN - || R=$?
      [ $R = 0 ] && [ $STOP = 0 ] && [ $PARTS = both ] && { run_proc lx-$ARM-fl fl 200 $FLPLAN - || R=$?; } ;;
  eros) run_proc eros-$ARM-ref ref 380 $REFPLAN $XFILE || R=$?
      [ $R = 0 ] && [ $STOP = 0 ] && [ $PARTS = both ] && { run_proc eros-$ARM-fl fl 260 $FLPLAN $XFILE || R=$?; } ;;
  card) run_proc card-v1t ref 250 va-s42,va-s43,va-s44 $XFILE || R=$?
      [ $R = 0 ] && [ $STOP = 0 ] && { run_proc card-file ref 250 va-s42,va-s43,va-s44 $CARD || R=$?; } ;;
esac
echo "job1749 $TAG end rc $R after $(($(date +%s) - START)) s, load1 $(cut -d' ' -f1 /proc/loadavg)"
exit $R
