#!/bin/bash
# Task 1717 part B (order o675): the LightX2V padding arms, mode fl only. A copy of task 1707's job1707.sh (the one
# with the serve word) for the driver t1717/drive1717b.py: our files in t1717/, the tree read in place from
# t1707/tree-d9649bb06011 (never written), plan arms fl, flp, flq, tx, txp. On f201 it runs under the box's broker.
# What follows is task 1707's header, kept for the shared rules.
# Lane side of task 1707 (a lane box has no broker): one process as a direct run, one model load. A cut-down copy of
# task 1686's job1686.sh (same environment, guards, stop path and exit codes), for the driver t1707/drive1707.py.
# Fixed: the staged tree t1700/tree-d9649bb06011 (read only: the driver runs from t1707/, the tree's root conftest
# is loaded with `-p conftest`), the build build-a29b7b89691c, the lane's venv, kernel cache and DiT cache.
# The caller holds the lane's lock on the project host:
#   ttp lock <lane> -- ssh -o BatchMode=yes <lane> <lane folder>/t1707/job1707.sh \
#     run <tag> <budget s, 150..570> <label> <fl|ref> <plan> [build] [eager]
#   ... job1707.sh stop <tag>   (SIGTERM to that job's body only; its loop stops the driver)
#   ... job1707.sh holders     (read only: who has a chip open)
# mode fl:  t2va + the LightX2V fl2v 4-step adapter; plan arms: fl
# mode ref: ref2va + the LightX2V ref2v 4-step adapter; plan arms: anc, a5, a8 (a5, a8: + t1707/in/ref-a5.wav, ref-a8.wav)
# plan: comma list of [w]<arm>-s<seed>; a leading w marks an untimed warm-up clip. A job runs its whole plan in order.
# build: a missing transformer leaf is converted and written to the DiT cache by the resumable writer; that job
#   renders nothing and ends with 7; send it again (while a build line shows progress) until the plan runs.
# eager: the audio decode runs eagerly (drive1663.py's setting) instead of the tree's own.
# Other inputs, by environment of this call: T1707_FIRST, T1707_LAST, T1707_PROMPT (default in/t1663/first.jpg,
# last.jpg, prompt.txt), T1707_A5, T1707_A8.
# Writes: t1707/out/<label>/ (results.jsonl, clips/, done|stopped), t1707/jobs/<tag>-<time>/ (job.log, stop),
# t1707/jobs/<tag>.pid, t1707/tmp/. Shared lane files as job1686.sh: the lock job.lock, the kernel cache cache/jit,
# HOME home/, and with `build` the new leaf under cache/dit.
# No reset, no chip write, no sudo. 570 s at most: the driver stops by itself before its deadline (budget - 30 s).
# A stop (a signal to this body, `stop <tag>`, the file t1707/stop/<tag>, or the budget at budget - 5 s) goes to the
# driver as its stop file, SIGTERM follows 4 s later, a stack dump (SIGUSR1) at 8 s, never SIGKILL. The body waits
# for the driver's own device close; only this job's own driver, and by `stop` its own job body, is signalled, by pid.
# Exit: 0 done (the whole plan ran), 7 stopped on time (send it again), 6 failed, 75 busy, 4 fewer than 32 chips,
# 3 a file is missing, 2 usage.
set -uo pipefail
ACT=${1:?run, stop or holders}; JOB=${2:-x}; BUDGET=${3:-570}; LABEL=${4:-}; KIND=${5:-}; PLAN=${6:-}
case $(hostname -s | tr A-Z a-z) in
bh-glx-803-c21u08) T=/mnt/raid/smarton/fasth3-c21u08 ;;
bh-glx-803-d30u08) T=/mnt/raid/smarton/fasth3-d30u08 ;;
om-f2-gbh01) T=/home/smarton/fasth3-f201 ;;
*) echo "job1717b: this is $(hostname -s), not yyz2-c21u08 or yyz2-d30u08"; exit 2 ;;
esac
Q=$T/t1717; BK=a29b7b89691c; B=$T/build-$BK; W=$T/t1707/tree-d9649bb06011; JIT=$T/cache/jit
START=$(date +%s)
job_say() { echo "job1717b $(TZ=America/Toronto date '+%H:%M:%S EST'): $*"; }
ms() { echo $(($(date +%s%N) / 1000000)); }
caught() {  # caught <pid> <mask>: does the driver catch that signal now (SigCgt of /proc/<pid>/status)? An uncaught one would end it.
  local c; c=$(awk '/^SigCgt/ {print $2}' /proc/$1/status 2> /dev/null)
  [ -n "$c" ] && [ $((0x$c & $2)) != 0 ]
}
nap() { sleep $1 & wait $!; }  # a sleep that a trapped signal ends at once
holders() {  # read only: a process with a chip open (same account: by open file), or a chip tool by its name
  local d p c
  for d in /proc/[0-9]*; do
    p=${d#/proc/}; [ "$p" != $$ ] || continue
    c=$( { tr '\0' ' ' < $d/cmdline; } 2> /dev/null | cut -c1-110)
    [ -n "$c" ] || continue
    if [ -r $d/fd ]; then
      ls -l $d/fd 2> /dev/null | grep -q /dev/tenstorrent && echo "open $p $c"
    else
      case $c in
        *ltx_server.precache_daemon*) ;;   # sulphur's host-only weight conversions: by its own text it opens no device
        *tt-burnin*|*tt_burnin*|*tt-flash*|*ltx_server*|*h3_worker*|*glx_reset*) echo "name $p $c" ;;
      esac
    fi
  done
  return 0
}
if [ $ACT = holders ]; then
  H=$(holders); echo "${H:-holders: none}" | head -n 8
  job_say "chips $(ls /dev/tenstorrent | grep -c '^[0-9]'), load $(cut -d' ' -f1-3 /proc/loadavg), READY $([ -e $T/READY ] && echo yes || echo NO)"
  exit 0
fi
case $JOB in ''|*[!A-Za-z0-9_-]*) echo "job tag: letters, digits, _ and - only"; exit 2 ;; esac
if [ $ACT = stop ]; then  # the caller's stop: SIGTERM to that job's body only; its loop below stops the driver
  p=$(cat $Q/jobs/$JOB.pid 2> /dev/null); case $p in ''|*[!0-9]*) job_say "stop $JOB: no such job"; exit 3 ;; esac
  c=$( { tr '\0' ' ' < /proc/$p/cmdline; } 2> /dev/null)
  case $c in *"${0##*/} run $JOB "*) ;; *) job_say "stop $JOB: not running (pid $p is not that job)"; exit 3 ;; esac
  kill -TERM $p || exit 3
  job_say "stop $JOB: SIGTERM to its job body, pid $p; it ends once its driver has closed the device"; exit 0
fi
[ $ACT = run ] || { echo "run, stop or holders"; exit 2; }
case $BUDGET in ''|*[!0-9]*) echo "budget in seconds"; exit 2 ;; esac
BUDGET=$((10#$BUDGET))
[ "$BUDGET" -ge 150 ] && [ "$BUDGET" -le 570 ] || { echo "budget 150..570 s, never more"; exit 2; }
case $LABEL in ''|*[!a-z0-9-]*) echo "label: a-z, 0-9 and -"; exit 2 ;; esac
case $KIND in
fl) AD=minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16; TR=transformer ;;
*) echo "mode: fl (part B has no ref arm)"; exit 2 ;;
esac
case $PLAN in ''|,*|*,|*,,*|*[!a-z0-9,-]*) echo "plan: tokens [w](fl|flp|flq|tx|txp)-s<seed>, joined by commas"; exit 2 ;; esac
A5=${T1707_A5:-$Q/in/ref-a5.wav}; A8=${T1707_A8:-$Q/in/ref-a8.wav}
FIRST=${T1707_FIRST:-$T/t1707/in/t1663/first.jpg}; LASTP=${T1707_LAST:-$T/t1707/in/t1663/last.jpg}; PROMPT=${T1707_PROMPT:-$T/t1707/in/t1663/prompt.txt}
PLONG=${T1717_PROMPT_LONG:-$Q/in/prompt-long.txt}
NEED=("$FIRST" "$LASTP" "$PROMPT")
for k in ${PLAN//,/ }; do  # the driver checks the plan again; here so that a bad plan opens nothing at all
  [[ $k =~ ^w?(flp|flq|fl|txp|tx)-s[0-9]{1,6}$ ]] || { echo "plan token '$k': [w](fl|flp|flq|tx|txp)-s<seed>"; exit 2; }
  case $KIND:${BASH_REMATCH[1]} in
  fl:fl|fl:tx) ;;
  fl:flp|fl:flq|fl:txp) NEED+=("$PLONG") ;;
  *) echo "plan token '$k': arm ${BASH_REMATCH[1]} does not fit mode $KIND (fl: fl, flp, flq, tx, txp)"; exit 2 ;;
  esac
done
BUILD=0; EAGER=0; SERVE=0
for w in "${@:7}"; do
  case $w in build) BUILD=1 ;; eager) EAGER=1 ;; serve) SERVE=1 ;; *) echo "extra word '$w': build, eager or serve"; exit 2 ;; esac
done
for f in "${NEED[@]}"; do
  case $f in /*) ;; *) echo "input file '$f': an absolute path"; exit 2 ;; esac
  case $f in *[!A-Za-z0-9_./-]*) echo "input file '$f': letters, digits, _ . / and - only"; exit 2 ;; esac
done
[ -e $T/READY ] || { job_say "the lane has no READY file: nothing opened"; exit 3; }
for f in $T/DONE-build $B/ttnn/ttnn/_ttnn.so $T/venv/bin/python $W/COMMIT $W/conftest.py $W/pytest.ini \
  $W/models/tt_dit/pipelines/minimax_h3/pipeline_minimax_h3_turbo.py $T/models/minimax-h3/model_index.json \
  $T/models/minimax-h3/$TR $T/models/lightx2v-h3-turbo/$AD.safetensors $T/home $JIT $T/cache/dit \
  $Q/drive1717b.py "${NEED[@]}"; do
  [ -e $f ] || { job_say "missing: ${f#$T/}; nothing opened"; exit 3; }
done
[ -s $B/ttnn/ttnn/_ttnn.so ] || { job_say "no finished build $B; nothing opened"; exit 3; }
grep -q '^# READY1717B' $Q/drive1717b.py || { job_say "the driver copy is not whole"; exit 3; }
# pytest takes conftest.py from the driver's folder and from the folder it runs in: neither may hold one
CWD=$Q/tmp/cwd
for f in $Q/conftest.py $CWD/conftest.py; do [ ! -e $f ] || { job_say "REFUSED: $f is there; nothing opened"; exit 3; }; done
OUT=$Q/out/$LABEL
J=$Q/jobs/$JOB-$(date +%m%d-%H%M%S)
mkdir -p $J $OUT $Q/tmp/job $CWD $Q/stop || exit 3
LOG=$J/job.log
# a leaf is cache/dit/<model>/<subfolder>/<key>/cache_dict.json (utils/cache.py); two globs, no walk of the tree
LEAF="${TR}_resident_adaln_${AD}_*/*/cache_dict.json"
if [ $BUILD = 0 ] && [ -z "$(compgen -G "$T/cache/dit/*/$LEAF")$(compgen -G "$T/cache/dit/*/*/$LEAF")" ]; then
  job_say "NOTE: no leaf like ${TR}_resident_adaln_${AD}_* seen under cache/dit: without \`build\` a missing leaf ends this job with 6"
fi
[ -e $Q/stop/$JOB ] && { job_say "stop file of $JOB is there, nothing opened"; exit 7; }
exec 9> $T/job.lock
flock -n 9 || { job_say "another FastH3 job holds $T/job.lock; nothing opened"; exit 75; }
H=$(holders)
if [ -n "$H" ]; then job_say "not started, the chips are held:"; echo "$H" | head -n 8; exit 75; fi
# all 32 chips or no job: fewer is told to Quad by note, never reset or repaired by us
N=$(ls /dev/tenstorrent 2> /dev/null | grep -c '^[0-9]')
[ "$N" = 32 ] || { job_say "not started: $N of 32 chips in /dev/tenstorrent; nothing opened"; exit 4; }
DL=$((START + BUDGET - 30))
cd $CWD || exit 3
left=$((DL - $(date +%s)))
# Kernel sources: TT_METAL_HOME=$B serves every ttnn/cpp and tt_metal kernel and header (the build copy holds the
# sources of its commit). TT_METAL_KERNEL_PATH=$W: the build copy has no models/; the tree's own kernels
# (models/tt_dit/.../kernels/*.cpp) are in $W, and nothing else is looked up there.
BASE=(PATH=$T/venv/bin:/usr/local/bin:/usr/bin:/bin HOME=$T/home TMPDIR=$Q/tmp/job LANG=C.UTF-8
  LD_LIBRARY_PATH=$B/build_Release/lib TT_METAL_HOME=$B TT_METAL_KERNEL_PATH=$W PYTHONPATH=$W:$B/ttnn:$B/tools
  PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TT_METAL_CACHE=$JIT TT_DIT_CACHE_DIR=$T/cache/dit
  MINIMAX_H3_DYNAMIC_LENGTH=0)
rm -f $OUT/stopped $OUT/done
# job1686.sh's pipeline switches without its three forced ones (no MINIMAX_H3_LOWRES_STEPS, no H3_SOL_ATTN, no Flash path)
RUN=(MINIMAX_H3_MODEL_PATH=$T/models/minimax-h3 LTX_TRACED=1 MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1
  T1707_ROOT=$T T1707_OUT=$OUT T1707_DEADLINE=$DL T1707_LABEL=$LABEL T1707_MODE=$KIND T1707_PLAN=$PLAN
  T1707_BUILD=$BUILD T1707_AUDIO_EAGER=$EAGER T1707_STOP=$J/stop T1707_JOB=$JOB T1707_SHA=$(cat $W/COMMIT)
  T1707_FIRST=$FIRST T1707_LAST=$LASTP T1707_PROMPT=$PROMPT T1707_A5=$A5 T1707_A8=$A8
  T1707_ADAPTERS=$T/models/lightx2v-h3-turbo T1717_PROMPT_LONG=$PLONG)
# serve (16:31 PST update of 12-12): the keys the serving project's worker env sets that reach the H3 denoise path
# (ltx-server ltx_server/config.py build_worker_env and h3.py OFF_ENV, its tree at 0ea3c1e4, read only), and
# T1707_SERVE=1: the driver adds serving's rungs (a rung every 2048 rows, worker.py h3_dense_ladder).
# MINIMAX_H3_DYNAMIC_LENGTH=0 and LTX_TRACED=1 are in both envs already. Left out, load side only:
# TT_DIT_CACHE_VERIFY, TT_DIT_HOST_WEIGHT_CACHE, TT_DIT_WARM_BUILD_ONLY, TT_METAL_KERNEL_PREWARM,
# TT_METAL_OPERATION_TIMEOUT_SECONDS.
if [ $SERVE = 1 ]; then
  RUN+=(T1707_SERVE=1 MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0 MINIMAX_H3_PROMPT_KEYFRAMES=1 MINIMAX_H3_LORA_STRENGTH=1.0)
  case $KIND in
  fl) RUN+=(MINIMAX_H3_VIDEO_SHIFT=6.0) ;;
  *) RUN+=(MINIMAX_H3_VIDEO_SHIFT=12.0 MINIMAX_H3_AUDIO_SHIFT=3.0) ;;
  esac
fi
job_say "start $JOB: mode $KIND, label $LABEL, plan $PLAN, build $BUILD, eager $EAGER, serve $SERVE, $left s to the deadline, tree $(cat $W/COMMIT) (${W##*/}), ${B##*/}, load $(cut -d' ' -f1 /proc/loadavg), log ${LOG#$T/}"
STOPF=$J/stop; rm -f $STOPF; echo $$ > $Q/jobs/$JOB.pid
TERMED=; trap 'TERMED=1' TERM HUP INT; trap ':' PIPE
# env execs nice, nice execs python: $! is the driver itself (nothing in between)
env -i "${BASE[@]}" "${RUN[@]}" nice -n 5 \
  $T/venv/bin/python -u -m pytest -c $W/pytest.ini --rootdir=$W -p conftest -sv -p no:cacheprovider --timeout=$((left + 20)) \
  $Q/drive1717b.py -k test_t1717b > $LOG 2>&1 &
PID=$!
# Stop path: the stop goes to the driver as a stop file, which it takes without a kernel signal; SIGTERM follows
# 4 s later only if the driver still runs and catches it,
# a stack dump (SIGUSR1) at 8 s; never SIGKILL: the driver's own exit closes the device, and this body waits for it.
WHY=; SENT=0; TERMSENT=; DUMPED=; i=0
while kill -0 $PID 2> /dev/null; do
  nap 0.25; i=$((i + 1)); now=$(date +%s)
  if [ -z "$WHY" ]; then
    if [ -n "$TERMED" ]; then WHY="TERMED a signal to this job body"
    elif [ -e $Q/stop/$JOB ]; then WHY="TERMED the stop file t1717/stop/$JOB"
    elif [ $now -ge $((START + BUDGET - 5)) ]; then WHY="STOPPED the budget of $BUDGET s"
    fi
    if [ -n "$WHY" ]; then SENT=$(ms); echo "$WHY" > $STOPF; job_say "stopping the driver by its stop file: $WHY; $(grep -E '^Sig(Blk|Ign|Cgt)' /proc/$PID/status 2> /dev/null | tr -s '\t\n' ' ')"; fi
    [ $((i % 240)) = 0 ] && job_say "running $((now - START)) s"
  elif [ -z "$TERMSENT" ] && [ $(($(ms) - SENT)) -ge 4000 ] && caught $PID 0x4000; then
    job_say "the driver still runs 4 s after the stop file: SIGTERM to pid $PID"; kill -TERM $PID 2> /dev/null; TERMSENT=1
  elif [ -z "$DUMPED" ] && [ $(($(ms) - SENT)) -ge 8000 ] && caught $PID 0x200; then
    job_say "the driver still runs 8 s after the stop: SIGUSR1 for a stack dump, no SIGKILL from here"; kill -USR1 $PID 2> /dev/null; DUMPED=1
  fi
done
wait $PID; rc=$?
if [ -n "$WHY" ]; then d=$(($(ms) - SENT)); job_say "the driver ended $((d / 1000)).$((d % 1000 / 100)) s after the stop, rc $rc: it closed the device itself"; fi
rm -f $Q/jobs/$JOB.pid
passed=$(grep -acE '^=+ 1 passed' $LOG)
# a stop that was there before the device open: the driver's gate skips the test, the device was never opened
skipped=0; if grep -aqF 'T1707 stopped before the device open' $LOG; then skipped=$(grep -acE '^=+ 1 skipped' $LOG); fi
errs() { grep -anE 'Error|Traceback|FAILED|TT_FATAL|TT_THROW|refus|not found' $LOG | head -n 4 | cut -c1-300; }
grep -aE 'T1707 (import|gate|body|load|loaded|build|clip|warn|stop|end)' $LOG | tail -n 30 | cut -c1-420
job_say "end $JOB after $(($(date +%s) - START)) s, rc $rc; rows: $(grep -ac '"total_s"' $OUT/results.jsonl 2> /dev/null) clip lines in ${OUT#$T/}/results.jsonl"
if [ $rc = 0 ] && [ $((passed + skipped)) -ge 1 ] && [ -e $OUT/done ]; then
  job_say "DONE $LABEL: $(head -c 300 $OUT/done | tr '\n' ' ')"; exit 0
fi
if [ $rc = 0 ] && [ $((passed + skipped)) -ge 1 ]; then
  job_say "STOPPED on time, send it again: ${WHY:+$WHY; }$(head -c 300 $OUT/stopped 2> /dev/null | tr '\n' ' ')"; exit 7
fi
job_say "FAILED rc $rc; first error lines, then the last 20 lines"; errs; tail -n 20 $LOG | cut -c1-300
exit 6
