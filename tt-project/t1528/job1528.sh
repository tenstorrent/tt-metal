#!/bin/bash
# FastH3 task 1528: own copy of tt-project/t1467/job1467.sh at fasth3-opt e586be182c02 (the wrapper as fixed by task 1486 in 358e9d4faac3),
# for the yyz2-d26u02 picture lane: on the box it is bin/job1528.sh; its CPUs there are 0,3,32,35,42-47 (the push checks keep 4,5,36-41,
# the CPU renders 4-31, weka 1,2,33,34, the ttproject spill 48-63). Nothing else differs. T1467_* names stay: job scripts read them.
# FastH3 task 1467: one device job on the Beanfield box yyz2-d35u08, as a job of tt-buddy's broker there (the broker
# came on 12-07 about 18:57 PST; tt-buddy's rule, owner msg #3077: "once the broker is on a box, jobs go through it").
# Runs ON THE BOX. A device mode starts only inside a broker job (tt-device-mcp run-bg, sent from blx04 by
# run1528.sh): outside one it refuses before anything is opened.
#   job1528.sh clip  TAG [BUDGET_S] [PLAN|-] [NOT_AFTER]  the twin job: task 1422's load recipe (label srv), its plan
#                                                         token (default ex4fl-10-f4-eu-s44), output in out/srvb
#   job1528.sh build TAG [BUDGET_S] [PLAN|-] [NOT_AFTER]  load the ErosMax v1t pipeline; missing weight-cache leaves
#                                                         are built and a cut job's tensors are kept for the next one
#   job1528.sh own   TAG [BUDGET_S] SCRIPT [NOT_AFTER]    another task's device command: bash $T/tasks/SCRIPT, with
#                                                         T1467_T, T1467_JOB, T1467_JOBDIR and T1467_DEADLINE (the
#                                                         second by which it has ended itself) in a clean environment
#   job1528.sh holders TAG                                read only, no device, by plain ssh: who holds a chip now
# NOT_AFTER: the second after which the job no longer starts (it waited too long in the broker's queue, so the box's
# status files must be read again); 0 = no limit.
# It ends by itself: BUDGET_S is at most 570 (default 570), never more. It resets nothing, calls no tt-device-mcp
# kill or reset and changes no setting of the box: it reads /proc and writes under /mnt/raid/smarton/fasth3-dev1452
# (its own HOME, TMPDIR and caches there). Its text goes to the broker's log and to jobs/_run/TAG/log, its exit code
# to jobs/_run/TAG/rc.
# Result (jobs/_run/TAG/rc, which run1528.sh reads): 0 done, 7 stopped on its time (run the same line with a new tag: it
# goes on), 6 failed, 3 inputs missing, 4 someone else holds the chips, 75 another FastH3 job runs, cancelled or queued
# too long, 2 bad arguments or not inside a broker job; 129..159 the device command died by a signal (128 + the signal).
# Exit code, which the broker reads: 0 when the command ended in order (result 0 or 7) or nothing was opened (2, 3, 4,
# 75; a refusal before the job's folder exists leaves no rc file, and run1528.sh then reports 98); 6 and 129..159 go to the broker as they are, so it checks the device by its own rules before the next job.
# The broker answers a job that did not exit 0 with its health gate, and one that died by a signal with a mesh reset
# and a full fabric check: on 12-08 a TERM that came 2 s after job 049's script had ended with rc 0 killed this shell
# (exit 143), and the reset that followed lost a chip (tt-buddy note 1117a7ba1ad70f6c). So a TERM, HUP or INT never
# ends this shell by itself, and the shell ends what the command left running before it exits.
set -uo pipefail
MODE=${1:?clip, build, own or holders}; JOB=${2:?job tag}; BUDGET=${3:-570}; ARG=${4:--}; NA=${5:-0}
T=/mnt/raid/smarton/fasth3-dev1452; SHA=74d30a3909cd40dedd637b3e458001c13a5e30f0; B=$T/tt-metal-${SHA:0:12}; W=$B
O=$T/out; R=$O/srvb; J=$T/jobs/$JOB; RUN=$T/jobs/_run/$JOB; U=$T/models/upscaler/upscaler.safetensors
START=$(date +%s); LOG=/dev/null
trap '' PIPE
# inside a broker job even a refusal exits 0 (its reason is in the log): the broker answers another code with its health gate
inbroker() { grep -q 'ttdev-job-' /proc/self/cgroup 2> /dev/null || [ -n "${TT_DEVICE_MCP_JOB_TAG:-}" ]; }
bad() { inbroker && exit 0; exit "$1"; }
both() { tee -a $LOG; }
say() { echo "job1528 $(TZ=America/Los_Angeles date '+%H:%M:%S PST'): $*" | both; }
case $MODE in build|clip|own|holders) ;; *) echo "clip, build, own or holders"; bad 2 ;; esac
case $JOB in ''|*[!A-Za-z0-9_-]*) echo "job tag: letters, digits, _ and - only"; bad 2 ;; esac
case $BUDGET in ''|*[!0-9]*) echo "budget in seconds"; bad 2 ;; esac
[ "$BUDGET" -ge 150 ] && [ "$BUDGET" -le 570 ] || { echo "budget 150..570 s, never more"; bad 2; }
case $NA in ''|*[!0-9]*) echo "not-after: a second of the epoch, or 0"; bad 2 ;; esac
case $(hostname -s) in bh-glx-803-d35u08) CPUL=16-31,48-63 ;; bh-glx-803-d26u02) CPUL=0,3,32,35,42-47 ;; *) echo "this is $(hostname -s), not a lane box"; bad 2 ;; esac

holders() {  # read only: who has a chip open. Same account: by open file, or a chip tool as the command itself
  # (Quad's CPU-only suite shards carry the tools' names inside long bash -c texts: they hold no chip).
  # Other accounts (their open files cannot be read): by command line.
  local d p c a0 a1
  for d in /proc/[0-9]*; do
    p=${d#/proc/}
    c=$( { tr '\0' ' ' < $d/cmdline; } 2> /dev/null | cut -c1-120)
    [ -n "$c" ] || continue
    if [ -r $d/fd ]; then
      if ls -l $d/fd 2> /dev/null | grep -q /dev/tenstorrent; then echo "open $p $c"; continue; fi
      read -r a0 a1 _ <<< "$c"
      case "${a0##*/} ${a1##*/}" in
        *job1528*|*job1452e*) ;;
        tt-smi\ *|tt-burnin\ *|tt_burnin\ *|tt-flash\ *|*\ tt-smi|*\ tt-burnin|*\ tt_burnin|*\ tt-flash) echo "name $p $c" ;;
      esac
    else
      case $c in *tt-smi*|*tt-burnin*|*tt_burnin*|*tt-flash*|*ltx_server*|*h3_worker*|*glx_reset*) echo "name $p $c" ;; esac
    fi
  done
}
if [ $MODE = holders ]; then
  H=$(holders)
  # a job of ours that is in the broker and has not ended (it may not have opened a chip yet): a job folder with a
  # broker id and no rc file, younger than the longest a job can last (queue 300 s + 570 s + 30 s)
  for d in $T/jobs/_run/*/; do
    [ -s "${d}jobid" ] && [ ! -e "${d}rc" ] && [ $(($(date +%s) - $(stat -c %Y "${d}jobid"))) -lt 1000 ] \
      && H="${H}${H:+$'\n'}ours: job $(basename "$d") (broker job $(head -c 8 "${d}jobid")) is in the broker and has not ended"
  done
  echo "${H:-holders: none}" | head -n 8 | cut -c1-200
  say "chips $(ls /dev/tenstorrent | wc -l), load $(cut -d' ' -f1-3 /proc/loadavg), DONE files $(ls $T | grep -c '^DONE-')"; exit 0
fi

# a device mode runs only as a job of tt-buddy's broker: its scope (ttdev-job-N.scope) or its job tag must be there
if ! grep -q 'ttdev-job-' /proc/self/cgroup 2> /dev/null && [ -z "${TT_DEVICE_MCP_JOB_TAG:-}" ]; then
  echo "job1528: $MODE runs only inside a job of tt-buddy's broker (tt-device-mcp run-bg); nothing started"; exit 2
fi
[ "$(id -un)" = smarton ] || { echo "job1528: runs as smarton, this is $(id -un); nothing started"; bad 2; }
mkdir -p $RUN $O/home $J $T/tmp/job $T/cache/jit $T/cache/dit || bad 3
LOG=$RUN/log
# RC is the lane's result (the rc file); the exit code is the broker's (the header says which is which)
RC=
trap 'r=$?; echo ${RC:-$r} > $RUN/rc' EXIT
# A stop signal before the command starts is remembered, while it runs it goes to the command (which ends itself
# within seconds), after it ended it is ignored: the default action never runs.
CPID=; TERMED=
trap 'TERMED=1; [ -z "$CPID" ] || kill -TERM $CPID 2> /dev/null' TERM HUP INT
refuse() { RC=$1; exit 0; }  # nothing was opened: the code goes to the rc file, the broker gets 0
echo $$ > $RUN/jobpid
[ ! -e $RUN/cancel ] || { say "cancelled before its start; nothing opened"; refuse 75; }
[ "$NA" = 0 ] || [ "$START" -le "$NA" ] || { say "it waited in the queue $((START - NA)) s past its start limit: read the box's status files again and send it anew; nothing opened"; refuse 75; }
if [ $MODE = own ]; then
  case $ARG in ''|-|/*|*..*|*[!A-Za-z0-9_./-]*) say "own: SCRIPT is a path under $T/tasks (letters, digits, _ . / -)"; refuse 2 ;; esac
  [ -f $T/tasks/$ARG ] || { say "missing: $T/tasks/$ARG"; refuse 3; }
  PLAN=$ARG
else
  PLAN=$ARG; [ "$PLAN" = - ] && PLAN=ex4fl-10-f4-eu-s44
  case $PLAN in ''|*[!a-z0-9,-]*) say "plan: tokens of a-z, 0-9 and -, joined by commas"; refuse 2 ;; esac
  for f in $T/DONE-eros $T/DONE-venv $T/DONE-check $T/DONE-parts $T/bin/drive1452.py $T/in/cases.json \
    $T/in/frames/ex4-first.png $T/models/v1/v1t.safetensors $T/models/minimax-h3/model_index.json; do
    [ -e $f ] || { say "missing: $f"; refuse 3; }
  done
  [ $MODE != clip ] || [ -e $T/DONE-upscaler ] || { say "missing: the upscaler file (DONE-upscaler)"; refuse 3; }
  mkdir -p $R || refuse 3
fi
exec 9> $T/job.lock
flock -n 9 || { say "another FastH3 job holds $T/job.lock; nothing opened"; refuse 75; }
H=$(holders)
if [ -n "$H" ]; then say "not started, the chips are held:"; echo "$H" | head -n 8 | both; refuse 4; fi
# The command runs under `timeout`, which makes a process group of its own for it (id $CPID, never this shell's group):
# what is still in that group after the command ended is the command's, and it is ended before this shell exits, so
# nothing of the job is left in the broker's scope.
read -r MYPG < /proc/$$/stat; MYPG=${MYPG##*) }; MYPG=$(set -- $MYPG; echo $3)
grp_left() {  # the pids still in the command's process group
  local d s
  [ -n "$CPID" ] && [ "$CPID" != "$MYPG" ] || return 0
  for d in /proc/[0-9]*; do
    read -r s < $d/stat || continue
    s=${s##*) }; set -- $s
    [ "${3:-}" != "$CPID" ] || echo ${d#/proc/}
  done 2> /dev/null
  return 0
}
reap() {  # TERM to each pid left (by pid, never to a process group), KILL to what is still there some seconds later
  local L p n lim
  L=$(grp_left); [ -n "$L" ] || return 0
  say "left by the command: $(for p in $L; do echo "$p $(tr '\0' ' ' < /proc/$p/cmdline 2> /dev/null | cut -c1-70);"; done | tr '\n' ' ')"
  kill -TERM $L 2> /dev/null
  lim=$((START + BUDGET - $(date +%s) - 5)); [ $lim -le 8 ] || lim=8
  for ((n = 0; n < lim; n++)); do sleep 1; L=$(grp_left); [ -n "$L" ] || return 0; done
  kill -KILL $L 2> /dev/null; sleep 1
  L=$(grp_left); [ -z "$L" ] || say "still there after KILL: $(echo $L)"
  return 0
}
[ -z "$TERMED" ] || { say "asked to stop before its start; nothing opened"; refuse 75; }

left=$((START + BUDGET - $(date +%s)))
# the command stops by itself 60 s before the end; TERM 35 s before it, KILL 10 s before it
if [ $MODE = own ]; then
  say "own job $JOB: budget $BUDGET s, script tasks/$ARG, chips $(ls /dev/tenstorrent | wc -l)"
  cd $J || refuse 3
  env -i PATH=/usr/local/bin:/usr/bin:/bin HOME=$O/home TMPDIR=$T/tmp/job LANG=C.UTF-8 T1467_T=$T T1467_JOB=$JOB \
    T1467_JOBDIR=$J T1467_DEADLINE=$((START + BUDGET - 60)) taskset -c $CPUL \
    timeout --preserve-status -s TERM -k 25 $((left - 35)) bash $T/tasks/$ARG > $J/run.log 2>&1 9>&- &
else
  ENVV=(PATH=$T/venv/bin:/usr/local/bin:/usr/bin:/bin HOME=$O/home TMPDIR=$T/tmp/job LANG=C.UTF-8
    LD_LIBRARY_PATH=$B/build_Release/lib TT_METAL_HOME=$B PYTHONPATH=$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1
    HF_HUB_OFFLINE=1 TT_METAL_CACHE=$T/cache/jit TT_DIT_CACHE_DIR=$T/cache/dit
    MINIMAX_H3_MODEL_PATH=$T/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1
    H3_TRANSFORMER_LAYOUT=comfy_pruned H3_TRANSFORMER_FILE=$T/models/v1/v1t.safetensors H3_SOL_ATTN=0 H3_VAE_TILE_OVERLAP=32
    MINIMAX_H3_QKV_MM_FIDELITY=hifi2 MINIMAX_H3_AGMM_MODE=balanced MINIMAX_H3_FF_UP_MM_FIDELITY=lofi
    MINIMAX_H3_SDPA_MM_FIDELITY=lofi T1422_LABEL=srv T1422_CASES=$T/in/cases.json T1422_FRAMES=$T/in/frames
    T1422_PLAN=$PLAN T1422_OPT= T1422_COMMIT=$SHA T1422_JOB=$JOB)
  KEYS="H3_SOL_ATTN H3_VAE_TILE_OVERLAP MINIMAX_H3_DYNAMIC_LENGTH MINIMAX_H3_QKV_MM_FIDELITY MINIMAX_H3_AGMM_MODE MINIMAX_H3_FF_UP_MM_FIDELITY MINIMAX_H3_SDPA_MM_FIDELITY"
  if [ -e $T/DONE-upscaler ]; then ENVV+=(MINIMAX_H3_LOWRES_UPSCALER=$U); KEYS="$KEYS MINIMAX_H3_LOWRES_UPSCALER"; fi
  ENVV+=("T1422_LOAD_KEYS=$KEYS")
  [ $MODE = build ] && ENVV+=(T1452_BUILD=1)
  DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t1467_${JOB//-/_}.py
  PY="$T/venv/bin/python -u -m pytest -c $W/pytest.ini --rootdir=$W -p no:cacheprovider"
  say "$MODE job $JOB: budget $BUDGET s, plan $PLAN, upscaler $([ -e $T/DONE-upscaler ] && echo yes || echo 'not yet'), chips $(ls /dev/tenstorrent | wc -l)"
  cp $T/bin/drive1452.py $DRV || refuse 3
  cd $O || refuse 3
  rm -f $R/stopped $R/done $R/build-stopped $R/build-loaded
  # an earlier job's clip error would count as "nothing missing" in the driver: it moves to that job's folder
  for f in $R/*.error; do [ -e "$f" ] && mv "$f" "$J/$(basename "$f").before"; done
  env -i "${ENVV[@]}" T1422_ROOT=$R T1422_DEADLINE=$((START + BUDGET - 60)) taskset -c $CPUL \
    timeout --preserve-status -s TERM -k 25 $((left - 35)) $PY -sv --timeout=$((left - 12)) "$DRV" -k test_t1422 > $J/run.log 2>&1 9>&- &
fi
CPID=$!
[ -z "$TERMED" ] || kill -TERM $CPID 2> /dev/null  # a stop that came between the check above and the start
hb=$(date +%s)
while kill -0 $CPID 2> /dev/null; do
  sleep 2
  now=$(date +%s)
  # a line a minute, so the broker never reads the job as silent
  [ $((now - hb)) -lt 60 ] || { hb=$now; say "running $((now - START)) s: $(tail -c 400 $J/run.log 2> /dev/null | tr '\r' '\n' | grep -a . | tail -n 1 | cut -c1-150)"; }
done
wait $CPID; prc=$?
# from here a stop signal is ignored (never back to the default action: that killed job 049 inside ends)
trap '' TERM HUP INT
[ -z "$TERMED" ] || say "a stop signal came while the command ran; it was passed on to it"
ends() {  # nothing left of the command, the box's state after the job, then the exit (result $1; the broker's code by the header)
  reap
  say "box after: chips $(ls /dev/tenstorrent | wc -l), still open: $(holders | wc -l), load $(cut -d' ' -f1-3 /proc/loadavg), /mnt/raid free $(df -h --output=avail /mnt/raid | tail -n 1 | tr -d ' ')"
  RC=$1
  case $1 in 0 | 7) say "result $1, exit 0 to the broker"; exit 0 ;; esac
  exit "$1"
}
errs() { grep -anE 'Error|Traceback|FAILED|TT_FATAL|TT_THROW|refus' $J/run.log | head -n 3 | cut -c1-260 | both; }
signalled() {
  case $prc in 129|13[0-9]|14[0-9]|15[0-9]) ;; *) return 0 ;; esac
  say "the device command died by signal $((prc - 128)) (rc $prc) after $(($(date +%s) - START)) s: this code goes to the broker as it is, so it checks the device before the next job"
  errs; tail -n 6 $J/run.log | cut -c1-220 | both
  ends $prc
}
if [ $MODE = own ]; then
  say "own script rc $prc, $(($(date +%s) - START)) s"
  [ $prc = 0 ] && { say "DONE own"; ends 0; }
  [ $prc = 7 ] && { say "STOPPED on time (the script's own rc 7)"; ends 7; }
  signalled
  say "FAILED (rc $prc); first error line and the log's end:"
  errs; tail -n 20 $J/run.log | cut -c1-220 | both
  ends 6
fi
rm -f $DRV
cat $J/run.log >> $R/run.log
passed=$(grep -acE '^=+ 1 passed' $J/run.log)
grep -a '"kind"' $R/setup.jsonl 2> /dev/null | grep -a "\"job\": \"$JOB\"" | cut -c1-330 | tail -n 12 | both
say "pytest rc $prc, passed $passed, $(($(date +%s) - START)) s; dit cache $(du -sh $T/cache/dit 2> /dev/null | cut -f1), jit cache $(du -sh $T/cache/jit 2> /dev/null | cut -f1)"
# a clip that raised is a failure of the job, whatever else it built
ERRF=$(ls $R/*.error 2> /dev/null | head -n 1)
if [ -n "$ERRF" ]; then signalled; say "FAILED clip (rc $prc): $(head -c 420 "$ERRF")"; errs; ends 6; fi
if [ $MODE = clip ] && [ $prc = 0 ] && [ "$passed" = 1 ] && [ -e $R/done ] && [ -e $R/srv-$PLAN.json ]; then say "DONE clip"; ends 0; fi
if [ $MODE = build ] && [ $prc = 0 ] && [ "$passed" = 1 ] && [ -e $R/build-loaded ] && { [ -e $R/done ] || [ ! -e $T/DONE-upscaler ]; }; then
  say "DONE build: $(cat $R/build-loaded)"; ends 0
fi
signalled
if [ -e $R/build-stopped ]; then say "STOPPED on time, tensors kept: $(cut -c1-260 $R/build-stopped)"; ends 7; fi
if [ "$passed" = 1 ] || [ -e $R/stopped ]; then say "STOPPED on time: $(head -c 200 $R/stopped 2> /dev/null)"; ends 7; fi
say "FAILED (rc $prc); first error line and the log's end:"
errs; tail -n 20 $J/run.log | cut -c1-220 | both
ends 6
