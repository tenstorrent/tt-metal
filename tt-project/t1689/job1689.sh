#!/usr/bin/env bash
# job1689.sh run <tag> <budget 150..570> <arm> [skip] [clips] [est] [clip need s] | stop <tag> | holders
# FastH3 task 1689, box side (yyz2-d30u08): ONE arm in one preemptable job, from job1682.sh. Both arms bind the
# ladder's tables without a forward. Arm TOP: the serving ladder of 69 rungs, every warm stage skipped, then the one
# clip `top` on rung 326,656 (an Out of Memory there is the result, nothing is tried again). Arm WARM: the tree's 18
# rungs, then the prompt warm, the audio decoder warm and the trace capture (vae skipped), no clip. The options: a skip
# list (vae,audio,prompt,traces or all), the clip list, est (audio=<s>) and the seconds a clip needs; `-` is empty.
#   run      one pytest process, one arm (drive1689.py). Exits: 0 the arm is done, 7 stopped on time
#            (send it again), 75 busy (nothing opened), 3 something is missing (nothing opened), 6 failed, 2 usage.
#            76 Quad's tray-test soak had not handed the box over in 300 s of the hold (nothing opened).
#   stop     SIGTERM to that job's body: it writes the stop file, the driver closes the device itself.
#   holders  who has the chips open.
# The caller holds the box's lock. No process is signalled but this job's own child; never SIGKILL.
set -uo pipefail
MODE=${1:?run, stop or holders}; JOB=${2:-x}; BUDGET=${3:-570}; ARM=${4:-}
SKIP=${5:--}; CLIPS=${6:--}; EST=${7:--}; CNEED=${8:-0}
T=/mnt/raid/smarton/fasth3-d30u08; IN=$T/in/t1689; O=$T/out; ROOT=$O/t1689
ADAPTER=$T/models/lightx2v-h3-turbo/minimax_h3_hyperflow_8step_v1.0.safetensors
START=$(date +%s)
say() { echo "job1689 $(TZ=America/Toronto date '+%H:%M:%S EST'): $*"; }
ms() { echo $(($(date +%s%N) / 1000000)); }
caught() { local c; c=$(awk '/^SigCgt/ {print $2}' /proc/$1/status 2> /dev/null); [ -n "$c" ] && [ $((0x$c & $2)) != 0 ]; }
nap() { sleep $1 & wait $!; }
[ "$(hostname -s)" = bh-glx-803-d30u08 ] || { echo "job1689: this is $(hostname -s), not yyz2-d30u08"; exit 2; }

holders() {
  local d p c
  for d in /proc/[0-9]*; do
    p=${d#/proc/}; [ "$p" != $$ ] || continue
    c=$( { tr '\0' ' ' < $d/cmdline; } 2> /dev/null | cut -c1-110)
    [ -n "$c" ] || continue
    if [ -r $d/fd ]; then
      ls -l $d/fd 2> /dev/null | grep -q /dev/tenstorrent && echo "open $p $c"
    else
      case $c in *tt-smi*|*tt-burnin*|*tt_burnin*|*tt-flash*|*ltx_server*|*h3_worker*|*glx_reset*) echo "name $p $c" ;; esac
    fi
  done
  return 0
}

if [ $MODE = holders ]; then
  H=$(holders); echo "${H:-holders: none}" | head -n 8
  say "chips $(ls /dev/tenstorrent | grep -c '^[0-9]'), load $(cut -d' ' -f1-3 /proc/loadavg), DONE $(ls $T | grep '^DONE-' | tr '\n' ' ')"
  exit 0
fi
if [ $MODE = stop ]; then
  case $JOB in ''|*[!A-Za-z0-9_-]*) echo "job tag: letters, digits, _ and - only"; exit 2 ;; esac
  p=$(cat $T/jobs/1689-$JOB/pid 2> /dev/null); case $p in ''|*[!0-9]*) say "stop $JOB: no such job"; exit 3 ;; esac
  c=$( { tr '\0' ' ' < /proc/$p/cmdline; } 2> /dev/null)
  case $c in *"${0##*/} run $JOB "*) ;; *) say "stop $JOB: not running (pid $p is not that job)"; exit 3 ;; esac
  kill -TERM $p || exit 3
  say "stop $JOB: SIGTERM to its job body, pid $p; it ends once its driver has closed the device"; exit 0
fi
[ $MODE = run ] || { echo "run, stop or holders"; exit 2; }
case $JOB in ''|*[!A-Za-z0-9_-]*) echo "job tag: letters, digits, _ and - only"; exit 2 ;; esac
case $BUDGET in ''|*[!0-9]*) echo "budget in seconds"; exit 2 ;; esac
[ "$BUDGET" -ge 150 ] && [ "$BUDGET" -le 570 ] || { echo "budget 150..570 s, never more"; exit 2; }
case $ARM in TOP|WARM) ;; *) echo "arm: TOP or WARM"; exit 2 ;; esac
for v in "$SKIP" "$CLIPS" "$EST" "$CNEED"; do case $v in *[!A-Za-z0-9,=._-]*) echo "bad option: $v"; exit 2 ;; esac; done
[ "$SKIP" != - ] || SKIP=; [ "$CLIPS" != - ] || CLIPS=; [ "$EST" != - ] || EST=; [ "$CNEED" != - ] || CNEED=0

# an arm that is done ends here: nothing is locked, nothing is opened
if [ -e $ROOT/$ARM/done ]; then
  for f in arm.json rungs.jsonl; do [ -s $ROOT/$ARM/$f ] || say "note: $ARM has its done file but no $f"; done
  say "DONE already: arm $ARM, $(head -c 300 $ROOT/$ARM/done | tr '\n' ' '); nothing opened"; exit 0
fi

TREE12=$(head -c 12 $IN/TREE 2> /dev/null | tr -d '\n')
case $TREE12 in *[!0-9a-f]*) say "bad TREE file in $IN; nothing opened"; exit 3 ;; esac
[ ${#TREE12} = 12 ] || { say "missing: in/t1689/TREE (12 hex of the staged commit); nothing opened"; exit 3; }
W=$T/tree1689-$TREE12
for f in $T/venv/bin/python $T/models/minimax-h3/transformer_ref $ADAPTER $IN/drive1689.py $IN/ref.mp4 $IN/prompt.txt \
  $IN/ADAPTER.sha256 $W/pytest.ini $W/models/tt_dit/tests/models/minimax_h3/common.py; do
  [ -e $f ] || { say "missing: ${f#$T/}; nothing opened"; exit 3; }
done
[ -s $W/COMMIT ] && [ -s $W/BUILD ] || { say "no staged tree $W (COMMIT and BUILD); nothing opened"; exit 3; }
[ "$(head -c 12 $W/COMMIT)" = "$TREE12" ] || { say "tree $W holds another commit than its name; nothing opened"; exit 3; }
[ "$(tail -n 1 $IN/drive1689.py)" = '# READY1689' ] || { say "the driver copy is not whole; nothing opened"; exit 3; }
K=$(head -c 40 $W/BUILD | tr -d '\n'); case $K in ''|*[!0-9a-f]*) say "bad BUILD file in $W"; exit 3 ;; esac
B=$T/build-$K
[ -e $T/DONE-build-$K ] && [ -d $B ] || { say "missing: build $K (DONE-build-$K and build-$K); nothing opened"; exit 3; }
WANT=$(head -c 64 $IN/ADAPTER.sha256)
case $WANT in *[!0-9a-f]*) say "bad ADAPTER.sha256 in $IN; nothing opened"; exit 3 ;; esac
[ ${#WANT} = 64 ] || { say "bad ADAPTER.sha256 in $IN; nothing opened"; exit 3; }
# sharded DiT weights as the served reference worker has them
FS="MINIMAX_H3_DIT_FSDP=1"

J=$T/jobs/1689-$JOB
mkdir -p $J $ROOT $T/home $T/tmp/job $T/cache/jit $T/cache/dit || exit 3
exec 9> $T/job.lock
flock -n 9 || { say "another FastH3 job holds $T/job.lock; nothing opened"; exit 75; }
# from here a `stop <tag>` finds this job: a stop that comes before the driver starts ends the job with nothing opened
STOPF=$J/stop; rm -f $STOPF; echo $$ > $J/pid
TERMED=; trap 'TERMED=1' TERM HUP INT; trap ':' PIPE
# Quad's tray-test soak on this box (reliability.sh in a traytest-land folder) resets the chips at each step and does
# not always hold the box's lock: timing-1 (17:31 EST 12-09) opened into its reset. Quad's side writes the soak a yield
# request for the lock's holder; the soak then ends its step, resets and writes YIELDED in its log folder. So a live
# soak must have handed the box over before the device opens here: YIELDED for this task, or YIELDED kept for 150 s of
# this hold (a stale one of the holder before would be cleared in that time). Waited for under the lock, at most 300 s,
# with nothing opened; then 76 (the chain sends the job again, three times at most). The budget runs from the gate's end.
soak() {  # the log folder of each live soak run
  local d p
  for d in ${T%/*}/traytest-land-*/relwork/log; do
    [ -s $d/reliability.pid ] || continue
    p=$(head -n 1 $d/reliability.pid | cut -d' ' -f1 | tr -dc 0-9); [ -n "$p" ] && [ -d /proc/$p ] || continue
    case "$( { tr '\0' ' ' < /proc/$p/cmdline; } 2> /dev/null)" in *reliability.sh*) echo $d ;; esac
  done
}
G0=$(date +%s); SEEN=0; SOAKD=
while :; do
  SOAKD=$(soak | head -n 1); [ -n "$SOAKD" ] || break
  now=$(date +%s)
  if [ -e $SOAKD/YIELDED ]; then
    [ $SEEN != 0 ] || SEEN=$now
    case "$(sed -n 's/^who=//p' $SOAKD/YIELDED 2> /dev/null | head -n 1)" in *1689*) break ;; esac
    [ $((now - SEEN)) -lt 150 ] || break
  else SEEN=0; fi
  [ -z "$TERMED" ] || { say "STOPPED on time, send it again: a signal while waiting for the soak; nothing opened"; exit 7; }
  if [ $((now - G0)) -ge 300 ]; then
    say "SOAK not handed over after $((now - G0)) s: $SOAKD has no YIELDED for this hold ($(tail -n 1 $SOAKD/reliability.log 2> /dev/null | cut -d'|' -f4,5 | cut -c1-140)); nothing opened"
    exit 76
  fi
  sleep 5
done
[ -z "$SOAKD" ] || say "soak gate: $SOAKD handed the box over ($(tr '\n' ' ' < $SOAKD/YIELDED 2> /dev/null | cut -c1-120)) after $(($(date +%s) - G0)) s of this hold"
START=$(date +%s)
H=$(holders)
if [ -n "$H" ]; then say "not started, the chips are held:"; echo "$H" | head -n 8; exit 75; fi

# the adapter file must be the one the stage host hashed; checked before the device opens
HAVE=$(nice -n 19 sha256sum $ADAPTER | head -c 64)
[ "$HAVE" = "$WANT" ] || { say "the adapter's sha256 is $HAVE, the stage host's copy has $WANT; nothing opened"; exit 3; }
[ -z "$TERMED" ] || { say "STOPPED on time, send it again: a signal to this job body before the driver started; nothing opened"; exit 7; }

DL=$((START + BUDGET - 30))
DRV=$W/models/tt_dit/tests/models/minimax_h3/drive1689.py
cp $IN/drive1689.py $DRV || exit 3
cd $O || exit 3
left=$((DL - $(date +%s)))
say "start $JOB: arm $ARM, skip '${SKIP}', clips '${CLIPS}', est '${EST}', clip need $CNEED s, budget $BUDGET s, $left s to the deadline, tree $(cut -c1-12 $W/COMMIT), build $K, adapter ${HAVE:0:12} ok after $(($(date +%s) - START)) s, ${FS:-fsdp as the tree resolves}, load $(cut -d' ' -f1 /proc/loadavg)"
# The served HyperFlow reference worker's keys: MINIMAX_H3_DYNAMIC_LENGTH=0, MINIMAX_H3_DIT_FSDP=1,
# MINIMAX_H3_LOWRES_STEPS=0, H3_SOL_ATTN=0, TT_DIT_WARM_BUILD_ONLY=1; adapter and shifts (12 / 3) by the driver.
# MINIMAX_H3_PROMPT_KEYFRAMES stays unset (serving sets it per request for start and last frame requests only).
env -i PATH=$T/venv/bin:/usr/local/bin:/usr/bin:/bin HOME=$T/home TMPDIR=$T/tmp/job LANG=C.UTF-8 \
  LD_LIBRARY_PATH=$B/build_Release/lib TT_METAL_HOME=$B TT_METAL_KERNEL_PATH=$W PYTHONPATH=$W:$B/ttnn:$B/tools \
  PYTHONDONTWRITEBYTECODE=1 \
  HF_HUB_OFFLINE=1 TT_METAL_CACHE=$T/cache/jit TT_DIT_CACHE_DIR=$T/cache/dit \
  MINIMAX_H3_MODEL_PATH=$T/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0 MINIMAX_H3_DRAM_PROBE=1 $FS \
  MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0 TT_DIT_WARM_BUILD_ONLY=1 \
  T1689_SKIP=$SKIP T1689_CLIPS=$CLIPS T1689_EST=$EST T1689_CLIP_NEED=$CNEED \
  T1689_ROOT=$ROOT T1689_ARM=$ARM T1689_SHA=$(cat $W/COMMIT) T1689_DEADLINE=$DL T1689_STOP_FILE=$STOPF \
  T1689_EX=$IN T1689_ADAPTERS=$T/models/lightx2v-h3-turbo/ T1689_BUILD=1 T1689_NEED=300 T1689_BROKER_JOB=$JOB \
  nice -n 5 $T/venv/bin/python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider --timeout=$((left + 20)) \
  "$DRV" -k test_t1689 > $J/run.log 2>&1 &
PID=$!
WHY=; SENT=0; TERMSENT=; DUMPED=; i=0
while kill -0 $PID 2> /dev/null; do
  nap 0.25; i=$((i + 1)); now=$(date +%s)
  if [ -z "$WHY" ]; then
    if [ -n "$TERMED" ]; then WHY="TERMED a signal to this job body"
    elif [ $now -ge $((START + BUDGET - 5)) ]; then WHY="STOPPED the budget of $BUDGET s"
    fi
    if [ -n "$WHY" ]; then SENT=$(ms); echo "$WHY" > $STOPF; say "stopping the driver by its stop file: $WHY; $(grep -E '^Sig(Blk|Ign|Cgt)' /proc/$PID/status 2> /dev/null | tr -s '\t\n' ' ')"; fi
    [ $((i % 240)) = 0 ] && say "running $((now - START)) s"
  elif [ -z "$TERMSENT" ] && [ $(($(ms) - SENT)) -ge 4000 ] && caught $PID 0x4000; then
    say "the driver still runs 4 s after the stop file: SIGTERM to pid $PID"; kill -TERM $PID 2> /dev/null; TERMSENT=1
  elif [ -z "$DUMPED" ] && [ $(($(ms) - SENT)) -ge 8000 ] && caught $PID 0x200; then
    say "the driver still runs 8 s after the stop: SIGUSR1 for a stack dump, no SIGKILL from here"; kill -USR1 $PID 2> /dev/null; DUMPED=1
  fi
done
wait $PID; rc=$?
if [ -n "$WHY" ]; then d=$(($(ms) - SENT)); say "the driver ended $((d / 1000)).$((d % 1000 / 100)) s after the stop, rc $rc: it closed the device itself"; fi
rm -f $DRV
cat $J/run.log >> $ROOT/run.log
passed=$(grep -acE '^=+ 1 passed' $J/run.log)
skipped=0; if grep -aqE 'T1689 (stopped before the device open|done already)' $J/run.log; then skipped=$(grep -acE '^=+ 1 skipped' $J/run.log); fi
grep -a 'T1689 ' $J/run.log | tail -n 16 | cut -c1-240
errs() { grep -anE 'Error|Traceback|FAILED|TT_FATAL|TT_THROW|refus' $J/run.log | head -n 3 | cut -c1-300; }
say "end $JOB after $(($(date +%s) - START)) s, rc $rc, load $(cut -d' ' -f1 /proc/loadavg)"
if [ $rc = 0 ] && [ $((passed + skipped)) -ge 1 ] && [ -e $ROOT/$ARM/done ]; then
  say "DONE arm $ARM: $(head -c 300 $ROOT/$ARM/done | tr '\n' ' ')"; exit 0
fi
if [ $rc = 0 ] && [ $((passed + skipped)) -ge 1 ]; then
  say "STOPPED on time, send it again: ${WHY:+$WHY; }$(head -c 300 $ROOT/$ARM/stopped 2> /dev/null | tr '\n' ' ')"; exit 7
fi
say "FAILED rc $rc${WHY:+ (after: $WHY)}; first error lines, then the last 20 lines"; errs; tail -n 20 $J/run.log | cut -c1-300
exit 6
