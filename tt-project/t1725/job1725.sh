#!/bin/bash
# t1725, lane side on yyz2-d30u08 (no broker there): one process as a direct run, one model load. A copy of task
# 1709's job1709.sh (same environment, guards, stop path and exit codes) for the driver t1725/drive1725.py
# (drive1717.py + T1725_KEEP) and for the device case of the head's test file.
# Fixed: build-a29b7b89691c (the only finished build on the box that the tip's tree runs on; it is one dispatch
# kernel fix behind the tip's own build 7521c0d87053), the lane's venv, kernel cache and DiT cache, mode ref
# (ref2va + the LightX2V ref2v 4-step adapter). The tree is t1725/tree-<12 hex>, staged read only.
# The caller holds `ttp lock yyz2-d30u08` on the project host:
#   job1725.sh run  <tag> <budget s, 150..570> <label> <tree 12 hex> <plan> [build] [keep]
#   job1725.sh case <tag> <budget s, 150..570> <label> <tree 12 hex>     (test_audio_minimax_h3.py -k as_the_pipeline_builds_it)
#   job1725.sh stop <tag> | holders
# plan: comma list of [w](anc|a5|a65|a8)-s<seed>; a leading w marks an untimed warm-up clip.
# keep: pipeline.keep_audio_encoder = True (cut 1), so ref_encode:audio is the encoder forward alone.
# Writes only under t1725/ (out/<label>/, jobs/, tmp/, stop/) and the lane's shared job.lock, cache/jit, home/.
# No reset, no chip write, no sudo. 570 s at most. Stop path as job1709.sh (stop file, SIGTERM at 4 s if caught,
# stack dump at 8 s, never SIGKILL); the device case has no stop file: it gets SIGINT (pytest's own teardown closes
# the device).
# Exit: 0 done, 7 stopped on time (send it again), 6 failed, 75 busy, 4 fewer than 32 chips, 3 a file is missing, 2 usage.
set -uo pipefail
ACT=${1:?run, case, stop or holders}; JOB=${2:-x}; BUDGET=${3:-570}; LABEL=${4:-}; TREE=${5:-}; PLAN=${6:-}; KIND=ref
case $(hostname -s) in
bh-glx-803-d30u08) T=/mnt/raid/smarton/fasth3-d30u08 ;;
*) echo "job1725: this is $(hostname -s), not yyz2-d30u08"; exit 2 ;;
esac
Q=$T/t1725; BK=a29b7b89691c; JIT=$T/cache/jit; B=$T/build-$BK
START=$(date +%s)
job_say() { echo "job1725 $(TZ=America/Los_Angeles date '+%H:%M:%S PST'): $*"; }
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
      case $c in *tt-smi*|*tt-burnin*|*tt_burnin*|*tt-flash*|*ltx_server*|*h3_worker*|*glx_reset*) echo "name $p $c" ;; esac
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
  case $c in *"${0##*/} run $JOB "*|*"${0##*/} case $JOB "*) ;; *) job_say "stop $JOB: not running (pid $p is not that job)"; exit 3 ;; esac
  kill -TERM $p || exit 3
  job_say "stop $JOB: SIGTERM to its job body, pid $p; it ends once its driver has closed the device"; exit 0
fi
[ $ACT = run ] || [ $ACT = case ] || { echo "run, case, stop or holders"; exit 2; }
case $BUDGET in ''|*[!0-9]*) echo "budget in seconds"; exit 2 ;; esac
BUDGET=$((10#$BUDGET))
[ "$BUDGET" -ge 150 ] && [ "$BUDGET" -le 570 ] || { echo "budget 150..570 s, never more"; exit 2; }
case $LABEL in ''|*[!a-z0-9-]*) echo "label: a-z, 0-9 and -"; exit 2 ;; esac
AD=minimax_h3_ref2v_turbo_4step_v1.0_768p_bf16; TR=transformer_ref
[[ $TREE =~ ^[0-9a-f]{12}$ ]] || { echo "tree: 12 hex digits of a staged t1725/tree-<commit>"; exit 2; }
W=$Q/tree-$TREE
[ $ACT = run ] || PLAN=wanc-s0   # the device case takes no plan
WARM2=; case $LABEL in srvw2*|srvw3*|srvw4*) WARM2=1 ;; esac   # the second run: one more warmup(rungs=...) after the clips, the swap's call
WARMR=; case $LABEL in srvw*) WARMR=90368:anc ;; esac   # the served-order job that calls warmup(rungs=...) at load, as serving's worker does
case $PLAN in ''|,*|*,|*,,*|*[!a-z0-9,-]*) echo "plan: tokens [w](anc|a5|a65|a8)-s<seed>, joined by commas"; exit 2 ;; esac
A65=$Q/in/ref-a65.wav; A5=${T1707_A5:-$T/t1707/in/ref-a5.wav}; A8=${T1707_A8:-$T/t1707/in/ref-a8.wav}
FIRST=${T1707_FIRST:-$T/in/t1663/first.jpg}; LASTP=${T1707_LAST:-$T/in/t1663/last.jpg}; PROMPT=${T1707_PROMPT:-$T/in/t1663/prompt.txt}
NEED=("$FIRST" "$LASTP" "$PROMPT")
for k in ${PLAN//,/ }; do  # the driver checks the plan again; here so that a bad plan opens nothing at all
  [[ $k =~ ^w?(anc|a5|a65|a8)-s[0-9]{1,6}$ ]] || { echo "plan token '$k': [w](anc|a5|a65|a8)-s<seed>"; exit 2; }
  case $KIND:${BASH_REMATCH[1]} in
  ref:anc) ;;
  ref:a5) NEED+=("$A5") ;;
  ref:a65) NEED+=("$A65") ;;
  ref:a8) NEED+=("$A8") ;;
  *) echo "plan token '$k': arm ${BASH_REMATCH[1]} does not fit mode ref"; exit 2 ;;
  esac
done
BUILD=0; EAGER=0; KEEP=0
for w in "${@:7}"; do
  case $w in build) BUILD=1 ;; keep) KEEP=1 ;; *) echo "extra word '$w': build or keep"; exit 2 ;; esac
done
CASE=$W/models/tt_dit/tests/models/minimax_h3/test_audio_minimax_h3.py
for f in "${NEED[@]}"; do
  case $f in /*) ;; *) echo "input file '$f': an absolute path"; exit 2 ;; esac
  case $f in *[!A-Za-z0-9_./-]*) echo "input file '$f': letters, digits, _ . / and - only"; exit 2 ;; esac
done
[ -e $T/READY ] || { job_say "the lane has no READY file: nothing opened"; exit 3; }
for f in $T/DONE-build-$BK $B/ttnn/ttnn/_ttnn.so $T/venv/bin/python $W/COMMIT $W/conftest.py $W/pytest.ini \
  $W/models/tt_dit/pipelines/minimax_h3/pipeline_minimax_h3_turbo.py $T/models/minimax-h3/model_index.json \
  $T/models/minimax-h3/$TR $T/models/lightx2v-h3-turbo/$AD.safetensors $T/home $JIT $T/cache/dit \
  $T/models/minimax-h3/audio_vae/diffusion_pytorch_model.safetensors $CASE $Q/drive1725.py "${NEED[@]}"; do
  [ -e $f ] || { job_say "missing: ${f#$T/}; nothing opened"; exit 3; }
done
[ -s $B/ttnn/ttnn/_ttnn.so ] || { job_say "no finished build $B; nothing opened"; exit 3; }
[ "$(cat $W/COMMIT | cut -c1-12)" = $TREE ] || { job_say "tree $W: its COMMIT file is not $TREE"; exit 3; }
grep -q '^# READY1707' $Q/drive1725.py && [ "$(grep -c T1725_KEEP $Q/drive1725.py)" = 1 ] || { job_say "the driver copy is not whole"; exit 3; }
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
  T1707_ROOT=$T T1707_OUT=$OUT T1707_DEADLINE=$DL T1707_LABEL=$LABEL T1707_MODE=$KIND T1707_PLAN=$PLAN T1717_WARM=$WARMR T1725_WARM2=$WARM2
  T1707_BUILD=$BUILD T1707_AUDIO_EAGER=$EAGER T1707_STOP=$J/stop T1707_JOB=$JOB T1707_SHA=$(cat $W/COMMIT)
  T1707_FIRST=$FIRST T1707_LAST=$LASTP T1707_PROMPT=$PROMPT T1707_A5=$A5 T1707_A8=$A8 T1707_A65=$A65 T1725_KEEP=$KEEP
  T1707_ADAPTERS=$T/models/lightx2v-h3-turbo)
job_say "start $JOB ($ACT): box yyz2-d30u08, label $LABEL, plan $PLAN, build-leaf $BUILD, keep_audio_encoder $KEEP, $left s to the deadline, tree HEAD $(cat $W/COMMIT) (${W##*/}), ${B##*/}, 1-min load $(cut -d' ' -f1 /proc/loadavg), free mem $(awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo) G, log ${LOG#$T/}"
R0=$(grep -ac '"total_s"' $OUT/results.jsonl 2> /dev/null); R0=${R0:-0}; WARMED=
STOPF=$J/stop; rm -f $STOPF; echo $$ > $Q/jobs/$JOB.pid
TERMED=; trap 'TERMED=1' TERM HUP INT; trap ':' PIPE
# env execs nice, nice execs python: $! is the driver itself (nothing in between)
if [ $ACT = run ]; then
  env -i "${BASE[@]}" "${RUN[@]}" nice -n 5 \
    $T/venv/bin/python -u -m pytest -c $W/pytest.ini --rootdir=$W -p conftest -sv -p no:cacheprovider --timeout=$((left + 20)) \
    $Q/drive1725.py -k test_t1707 > $LOG 2>&1 &
  PID=$!
else  # the head's own device case, run from its tree (its conftest files apply as in the repo)
  cd $W || exit 3
  env -i "${BASE[@]}" MINIMAX_H3_MODEL_PATH=$T/models/minimax-h3 nice -n 5 \
    $T/venv/bin/python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
    $CASE -k as_the_pipeline_builds_it > $LOG 2>&1 &
  PID=$!
fi
# Stop path: the stop goes to the driver as a stop file, which it takes without a kernel signal; SIGTERM follows
# 4 s later only if the driver still runs and catches it,
# a stack dump (SIGUSR1) at 8 s; never SIGKILL: the driver's own exit closes the device, and this body waits for it.
WHY=; SENT=0; TERMSENT=; DUMPED=; i=0
while kill -0 $PID 2> /dev/null; do
  nap 0.25; i=$((i + 1)); now=$(date +%s)
  if [ -z "$WHY" ]; then
    if [ -n "$TERMED" ]; then WHY="TERMED a signal to this job body"
    elif [ -e $Q/stop/$JOB ]; then WHY="TERMED the stop file t1725/stop/$JOB"
    elif [ $now -ge $((START + BUDGET - 5)) ]; then WHY="STOPPED the budget of $BUDGET s"
    fi
    if [ -z "$WARMED" ] && [ $((i % 4)) = 0 ] && [ "$(grep -ac '"total_s"' $OUT/results.jsonl 2> /dev/null || true)" != "$R0" ] && [ -s $OUT/results.jsonl ]; then touch $J/warm.mark; WARMED=1; fi
    if [ -n "$WHY" ] && [ $ACT = case ]; then SENT=$(ms); TERMSENT=1; job_say "stopping the device case: $WHY; SIGINT to pytest, pid $PID"; caught $PID 0x2 && kill -INT $PID 2> /dev/null
    elif [ -n "$WHY" ]; then SENT=$(ms); echo "$WHY" > $STOPF; job_say "stopping the driver by its stop file: $WHY; $(grep -E '^Sig(Blk|Ign|Cgt)' /proc/$PID/status 2> /dev/null | tr -s '\t\n' ' ')"; fi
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
cp $LOG $OUT/run.log 2> /dev/null
passed=$(grep -acE '^=+ 1 passed' $LOG)
# a stop that was there before the device open: the driver's gate skips the test, the device was never opened
skipped=0; if grep -aqF 'T1707 stopped before the device open' $LOG; then skipped=$(grep -acE '^=+ 1 skipped' $LOG); fi
errs() { grep -anE 'Error|Traceback|FAILED|TT_FATAL|TT_THROW|refus|not found' $LOG | head -n 4 | cut -c1-300; }
grep -aE 'T1707 (import|gate|body|load|loaded|build|clip|warn|stop|end)' $LOG | tail -n 30 | cut -c1-420
if [ -e $J/warm.mark ]; then job_say "kernel-cache files written after the first clip of this job (0 = no kernel build in the timed clips): $(find $JIT -type f -newer $J/warm.mark 2> /dev/null | wc -l); by suffix: $(find $JIT -type f -newer $J/warm.mark 2> /dev/null | sed 's/.*\///; s/.*\.//' | sort | uniq -c | sort -rn | head -n 6 | tr -s ' \n' ' ')"; fi
job_say "DRAM fallback or rung lines in the log: $(grep -aciE 'fallback|falls back|lower rung' $LOG)"
if [ $ACT = case ]; then
  grep -a 'PERF audio_encode pipeline build' $LOG | sed 's/^.*PERF/PERF/' | cut -c1-200 | tee $OUT/rows.txt
  grep -aE '^=+ .*(passed|failed|error|skipped)' $LOG | tail -n 1 | cut -c1-200 | tee -a $OUT/rows.txt
  job_say "end $JOB (device case) after $(($(date +%s) - START)) s, rc $rc, tree HEAD $(cat $W/COMMIT), ${B##*/}, 1-min load $(cut -d' ' -f1 /proc/loadavg)" | tee -a $OUT/rows.txt
  if [ $rc = 0 ] && [ $passed -ge 1 ] && [ "$(grep -ac 'PERF audio_encode pipeline build' $LOG)" -ge 2 ]; then touch $OUT/done; job_say "DONE $LABEL"; exit 0; fi
  job_say "FAILED rc $rc; first error lines, then the last 20 lines"; errs; tail -n 20 $LOG | cut -c1-300
  exit 6
fi
job_say "end $JOB after $(($(date +%s) - START)) s, rc $rc; rows: $(grep -ac '"total_s"' $OUT/results.jsonl 2> /dev/null) clip lines in ${OUT#$T/}/results.jsonl"
if [ $rc = 0 ] && [ $((passed + skipped)) -ge 1 ] && [ -e $OUT/done ]; then
  job_say "DONE $LABEL: $(head -c 300 $OUT/done | tr '\n' ' ')"; exit 0
fi
if [ $rc = 0 ] && [ $((passed + skipped)) -ge 1 ]; then
  job_say "STOPPED on time, send it again: ${WHY:+$WHY; }$(head -c 300 $OUT/stopped 2> /dev/null | tr '\n' ' ')"; exit 7
fi
job_say "FAILED rc $rc; first error lines, then the last 20 lines"; errs; tail -n 20 $LOG | cut -c1-300
exit 6
