#!/bin/bash
# lx1886.sh <tag> <budget 150..570> <before|after>
# Task 1886, box side (yyz2-d30u08), the lx cell: LightX2V (4 forwards) on the reference route with a voice, what
# tt-project/t1749/job1749.sh did for `lx <arm> ref` (its driver, env block, plan and exit codes, unchanged). Called by
# voice1886.sh inside the broker kit's job.sh. Against job1749.sh: the tree comes from the side (before =
# tree-cfce12888e58, after = tree-7fb3b2075fbd, the encoder kept by default), Q and the output are under t1886, the
# broker's device mask goes on to the driver as set (job1856.sh's MASK), chip clock lines, and only the lx reference
# process is left (no first+last process, no ErosMax one-pass and no card process here).
#   lx-<side>-ref  reference route: warm-up in serving's order with no sound (both sizes traced), one more no-sound
#                  clip, then per seed b = no sound, c = a soundtrack this process has not seen, d = c's again
# Both trees on build a29b7b89691c. Output: t1886/out/<side>/lx.
# A finished process is skipped on a resend; a partial one is moved aside and run again from its start.
# Exit: 0 done, 7 send again, 6 failed, 3 a file is missing, 4 chips, 75 busy, 2 usage.
set -uo pipefail
TAG=${1:?tag}; BUDGET=${2:?budget}; SIDE=${3:?before or after}
T=/mnt/raid/smarton/fasth3-d30u08; Q=$T/t1886; B=$T/build-a29b7b89691c; DRV=$Q/bin/drive1749.py; IN=$T/t1749/in
case $SIDE in
  before) W=$T/tree-cfce12888e58 ;;
  after) W=$T/tree-7fb3b2075fbd ;;
  *) echo "side: before or after"; exit 2 ;;
esac
KEEP=default
START=$(date +%s)
[ "$(hostname -s)" = bh-glx-803-d30u08 ] || { echo "lx1886: not yyz2-d30u08"; exit 2; }
{ [ "$BUDGET" -ge 150 ] && [ "$BUDGET" -le 570 ]; } || { echo "budget 150..570"; exit 2; }
case $TAG in *[!A-Za-z0-9_-]*) echo "tag chars"; exit 2 ;; esac
[ -e $T/READY ] && [ ! -e $T/HOLD ] && [ ! -e $T/NOT-USABLE ] || { echo "no READY, or HOLD or NOT-USABLE"; exit 75; }
for f in $DRV $W/COMMIT $W/pytest.ini $W/conftest.py $B/build_Release/lib $IN/first.jpg $IN/last.jpg $IN/prompt.txt $IN/voiceA-ref.wav \
    $IN/voiceB-ref.wav $IN/voiceA-2nd.wav $T/models/minimax-h3/transformer_ref $T/models/lightx2v-h3-turbo $T/venv/bin/python; do
  [ -e $f ] || { echo "lx1886: missing $f"; exit 3; }
done
[ "$(cut -c1-12 $W/COMMIT)" = "${W##*tree-}" ] || { echo "lx1886: $W/COMMIT is not ${W##*tree-}"; exit 3; }
mkdir -p $Q/cwd $Q/out/$SIDE $T/tmp/job $T/cache/jit $T/cache/dit $T/home
# the device mask the broker gives its job goes on to the driver as set; set empty means the devices are hidden
if [ -n "${TT_VISIBLE_DEVICES+x}" ]; then
  [ -n "$TT_VISIBLE_DEVICES" ] || { echo "lx1886: TT_VISIBLE_DEVICES is set empty inside the job (devices hidden); nothing opened"; exit 75; }
  MASK="TT_VISIBLE_DEVICES=$TT_VISIBLE_DEVICES"; echo "lx1886: device mask from the broker: set"
else MASK=; echo "lx1886: device mask from the broker: not set"; fi
exec 9> $T/job.lock; flock -n 9 || { echo "lx1886: another job holds job.lock"; exit 75; }
clk() { cat /sys/class/tenstorrent/*/tt_aiclk 2> /dev/null | sort -n | uniq -c | awk '{printf "%s chips at %s MHz; ", $1, $2}'; }
N=$(ls /dev/tenstorrent 2> /dev/null | grep -c '^[0-9]'); [ "$N" = 32 ] || { echo "CHIPS: $N of 32; nothing opened"; exit 4; }
holders() { local d p; for d in /proc/[0-9]*; do p=${d#/proc/}; [ "$p" != $$ ] || continue; ls -l $d/fd 2> /dev/null | grep -q /dev/tenstorrent && echo "open $p $(tr '\0' ' ' < $d/cmdline | cut -c1-100)"; done; return 0; }
H=$(holders); [ -z "$H" ] || { echo "chips held: $H" | head -n 4; exit 75; }
DL=$((START + BUDGET - 30)); CUR=
PYT="$T/venv/bin/python -u -m pytest -c $W/pytest.ini --rootdir=$W -p conftest -sv -p no:cacheprovider $DRV -k test_t1707"
STOP=0; trap 'STOP=1; [ -n "$CUR" ] && touch $CUR/stop' TERM INT HUP; trap ':' PIPE
echo "lx1886 $TAG: lx $SIDE ref, tree $(cat $W/COMMIT), keep $KEEP, load1 $(cut -d' ' -f1 /proc/loadavg), chip clock (AICLK): $(clk)"

run_proc() {  # <name> <ref|fl> <least seconds left> <plan>
  local n=$1 mode=$2 min=$3 plan=$4 O=$Q/out/$SIDE/lx left rc PID warm=
  [ -e $O/done ] && { echo "proc $n: done before this job"; return 0; }
  left=$((DL - $(date +%s)))
  [ $left -ge $min ] || { echo "proc $n: $left s left, under $min s: next job"; return 7; }
  [ -e $O ] && mv $O $O-part-$(date +%s)
  mkdir -p $O; CUR=$O
  [ $mode = ref ] && warm=77824:anc,79872:anc
  ( cd $Q/cwd && env -i PATH=$T/venv/bin:/usr/local/bin:/usr/bin:/bin HOME=$T/home TMPDIR=$T/tmp/job LANG=C.UTF-8 $MASK \
    LD_LIBRARY_PATH=$B/build_Release/lib TT_METAL_HOME=$B TT_METAL_KERNEL_PATH=$W PYTHONPATH=$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 \
    HF_HUB_OFFLINE=1 TT_METAL_CACHE=$T/cache/jit TT_DIT_CACHE_DIR=$T/cache/dit \
    MINIMAX_H3_MODEL_PATH=$T/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 \
    T1707_SERVE=1 T1717_WARM=$warm T1744_KEEP=$KEEP \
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
R=0
run_proc lx-$SIDE-ref ref 290 $REFPLAN || R=$?
echo "lx1886 $TAG end rc $R after $(($(date +%s) - START)) s, load1 $(cut -d' ' -f1 /proc/loadavg), chip clock (AICLK): $(clk)"
exit $R
