#!/bin/bash
# t1675, box side (lane yyz2-d30u08 of harness/bin/fasth3-lanes.txt): one device job of the Flash 10 s text op-group
# profile (RULE-1675.md). Made from t1672/abjob1672.sh (arms, stop path of commit 610bb9728a6a) and t1667/job1667.sh
# (the read-only wait for Quad's live soak). A job runs its arms one after the other, each its own process with the
# device closed in between, under one budget:
#   o = our tip as served, unprofiled: tree-f45ee407c95d on build-a29b7b89691c, warm-up + 3 timed clips
#   p = our tip under tt-metal's streaming profiler (FIFO 32 MiB, own JIT cache cache/jit_prof1675): warm-up clip and
#       one steady clip, each stopped at the audio SectionStart; the op table is written when the device closes
#   q = the author's branch under the profiler: t1675/tree-his on t1675/main-his (this task's own copies of task
#       1672's tree-4bf18ea1f153 and main-87a83b29395d; 1672's folders are only read), own JIT cache t1675/jit_prof_his,
#       weight cache t1675/dit-his (links to 1672's files: a new file would land here, not there), no switch set
#   d = our tip unprofiled with MINIMAX_H3_DYNAMIC_LENGTH=1 (the one switch that differs), only with 120 s left
# The caller holds the lane's lock, on the project host:
#   ttp lock yyz2-d30u08 -- ssh -o BatchMode=yes yyz2-d30u08 <lane folder>/bin/job1675.sh <tag> <budget s> <arms: p|q|op|opd> <n>
# Labels ss1675<arm><n> (out/<label>/): prof.<tag>.c<clip>.json (op-id records per clip) and ops.<tag>.csv.
# A stop (a signal to this body, or the budget) goes to the driver as its stop file, SIGTERM 4 s later if it is
# caught, a stack dump at 8 s, never SIGKILL: the driver closes the device itself. No reset, no chip write, no sudo.
# Budget 150..570 s, counted from the end of the soak wait (at most 300 s, no device open in it).
# Exit: 0 every arm done, 7 an arm stopped on time (its files stay), 75 busy, 76 Quad's soak did not hand over,
# 4 fewer than 32 chips, 6 failed (a later arm is then not started), 3 input missing, 2 bad use.
set -uo pipefail
T=$(cd "$(dirname "$0")/.." && pwd); O=$T/out; X=$T/t1672; Y=$T/t1675
say() { echo "job1675 $(TZ=America/Toronto date '+%H:%M:%S EST'): $*"; }
case $T in */fasth3-[a-z0-9]*) ;; *) echo "job1675: $T is no lane folder"; exit 2 ;; esac
case $(hostname -s) in *-"${T##*/fasth3-}") ;; *) echo "job1675: this is $(hostname -s), not the box of $T"; exit 2 ;; esac
if [ "${1:-}" = --stop ]; then   # job1675.sh --stop <tag>: SIGTERM to that job's own body, by the pid it wrote, if it still is one
  case ${2:-} in ''|*[!A-Za-z0-9_-]*) echo "job tag: letters, digits, _ and - only"; exit 2 ;; esac
  p=$(tr -dc 0-9 < $T/jobs/$2/pid 2> /dev/null)
  [ -n "$p" ] && [ -d /proc/$p ] || { echo "job1675: no live job body for $2"; exit 0; }
  case "$( { tr '\0' ' ' < /proc/$p/cmdline; } 2> /dev/null)" in
  *job1675.sh*) kill -TERM $p; echo "job1675: SIGTERM to the job body $p of $2" ;;
  *) echo "job1675: pid $p is no job body" ;;
  esac
  exit 0
fi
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
JOB=${1:-}; BUDGET=${2:-570}; ARMS=${3:-}; NUM=${4:-}
case $JOB in ''|*[!A-Za-z0-9_-]*) echo "job tag: letters, digits, _ and - only"; exit 2 ;; esac
case $BUDGET in ''|*[!0-9]*) echo "budget in seconds"; exit 2 ;; esac
[ "$BUDGET" -ge 150 ] && [ "$BUDGET" -le 570 ] || { echo "budget 150..570 s, never more"; exit 2; }
case $ARMS in p|q|op|opd) ;; *) echo "arms: p, q, op or opd"; exit 2 ;; esac
case $NUM in [1-9]) ;; *) echo "n: 1..9"; exit 2 ;; esac
PLAN_T=wex4s-n243-f6-t-s44,ex4s-n243-f6-t-s44,ex4s-n243-f6-t-s42,ex4s-n243-f6-t-s43
PLAN_P=wex4s-n243-f6-t-s44,ex4s-n243-f6-t-s44
FIFO=32; CLOSE_S=$((5 * FIFO + 30))
WO=$T/tree-f45ee407c95d; BO=$T/build-a29b7b89691c; WH=$Y/tree-his; BH=$Y/main-his
for f in DONE-check-a29b7b89691c DONE-build-a29b7b89691c DONE-venv DONE-small DONE-flash DONE-base in/cases.json \
  in/frames/ex4-first.png in/frames/ex4-last.png models/minimax-h3/model_index.json models/flash/fl2va_bf16/config.json \
  t1675/DONE-stage1675 t1675/in/drive_ours1675.py t1675/in/drive_his1675.py t1675/in/prof1675.py t1675/in/SHA256SUMS \
  tree-f45ee407c95d/COMMIT build-a29b7b89691c/ttnn/ttnn/_ttnn.so t1675/tree-his/COMMIT t1675/main-his/ttnn/ttnn/_ttnn.so \
  t1675/main-his/build_Release/lib t1675/main-his/runtime/sfpi t1675/dit-his/minimax-h3 t1672/in/dit-manifest.txt; do
  [ -e $T/$f ] || { say "missing: $f; nothing opened"; exit 3; }
done
(cd $Y/in && sha256sum -c --quiet SHA256SUMS) || { say "a staged file is not whole; nothing opened"; exit 3; }
case $ARMS in *q*)
  LEFT=$(LC_ALL=C comm -23 <(LC_ALL=C sort $X/in/dit-manifest.txt) <(cd $Y/dit-his/minimax-h3 && find -L . -type f -printf '%s %P\n' | LC_ALL=C sort) | wc -l)
  [ "$LEFT" = 0 ] || { say "his weight cache (links) lacks $LEFT of $(wc -l < $X/in/dit-manifest.txt) files; nothing opened"; exit 3; } ;;
esac
[ ! -e $BO/KERNELS-1652 ] || { say "$BO carries another task's kernel files: not the tip; nothing opened"; exit 3; }
J=$T/jobs/$JOB
mkdir -p $J $T/home $T/tmp/job $T/cache/jit $T/cache/dit $T/cache/jit_prof1675 $Y/jit_prof_his || exit 3
exec 9> $T/job.lock
flock -n 9 || { say "another FastH3 job holds $T/job.lock; nothing opened"; exit 75; }
ms() { echo $(($(date +%s%N) / 1000000)); }
caught() {  # caught <pid> <mask>: does the driver catch that signal now (SigCgt of /proc/<pid>/status)? An uncaught one would kill it.
  local c; c=$(awk '/^SigCgt/ {print $2}' /proc/$1/status 2> /dev/null)
  [ -n "$c" ] && [ $((0x$c & $2)) != 0 ]
}
nap() { sleep $1 & wait $!; }   # a trapped signal ends the wait at once: a SIGTERM to this body is seen without delay
errs() { grep -anE 'Error|Traceback|FAILED|TT_FATAL|TT_THROW|refus|[Tt]imed? ?out' $1 | head -n 4 | cut -c1-300; }
STOPF=$J/stop-request; echo $$ > $J/pid
TERMED=; trap 'TERMED=1' TERM HUP INT; trap ':' PIPE
# Quad's live soak (read only, as t1667/job1667.sh): a reliability.sh whose pid file is live holds the chips between
# its cycles; it hands over by writing YIELDED. Wait for that file at most 300 s with no device open, else exit 76.
soak() {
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
    case "$(sed -n 's/^who=//p' $SOAKD/YIELDED 2> /dev/null | head -n 1)" in *1675*) break ;; esac
    [ $((now - SEEN)) -lt 150 ] || break
  else SEEN=0
  fi
  [ -z "$TERMED" ] || { say "STOPPED on time, send it again: a stop was asked in the soak wait; nothing opened"; exit 7; }
  if [ $((now - G0)) -ge 300 ]; then say "SOAK not handed over in 300 s ($SOAKD); nothing opened"; exit 76; fi
  nap 5
done
[ -z "$SOAKD" ] || say "Quad's soak handed over ($SOAKD) after $(($(date +%s) - G0)) s"
# quiet box (RULE-1675.md: load1 under 8 at an arm's start): the lock's last holder has just ended, so let the 1-minute
# load settle for at most 90 s, no device open; past that the arms run and their rows say "loaded"
Q0=$(date +%s)
while [ -z "$TERMED" ] && [ $(($(date +%s) - Q0)) -lt 90 ] && awk '{exit !($1 >= 8)}' /proc/loadavg; do nap 5; done
say "load $(cut -d' ' -f1-3 /proc/loadavg) after a settle wait of $(($(date +%s) - Q0)) s"
START=$(date +%s)
stoploop() {  # stoploop <the second the budget stop is due> <its name>: waits for $PID, the driver; sets rc and WHY
  WHY=; SENT=0; TERMSENT=; DUMPED=; i=0
  while kill -0 $PID 2> /dev/null; do
    nap 0.25; i=$((i + 1)); now=$(date +%s)
    if [ -z "$WHY" ]; then
      if [ -n "$TERMED" ]; then WHY="TERMED a signal to this job body"
      elif [ $now -ge $1 ]; then WHY="STOPPED $2"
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
}
END=$((START + BUDGET - 30))   # the last arm's deadline; the budget stop follows 25 s later
arm() {  # arm <o|p|q|d> <deadline second>: one process; sets ARC (0 done, 7 stopped on time, 6 failed, 75 busy, 4 chips)
  local a=$1 DL=$2 W B LABEL ROOT DRV SRC left H N passed t0 l0 PLAN JIT DIT
  local -a SW PEX
  LABEL=ss1675$a$NUM; ROOT=$O/$LABEL; mkdir -p $ROOT || { ARC=6; return; }
  H=$(holders)
  if [ -n "$H" ]; then say "arm $a not started, the chips are held:"; echo "$H" | head -n 8; ARC=75; return; fi
  # all 32 chips or no job: fewer is told to Quad by note, never reset or repaired by us
  N=$(ls /dev/tenstorrent 2> /dev/null | grep -c '^[0-9]')
  [ "$N" = 32 ] || { say "arm $a not started: $N of 32 chips in /dev/tenstorrent; nothing opened"; ARC=4; return; }
  left=$((DL - $(date +%s)))
  [ $left -ge 60 ] || { say "arm $a not started: $left s to its deadline"; ARC=7; return; }
  SW=(); PEX=(); PLAN=$PLAN_T
  if [ $a = q ]; then
    # his branch as he runs it: no H3_, MINIMAX_H3_, TT_DIT_ or LTX_ switch, only the model and cache paths
    W=$WH; B=$BH; SRC=$Y/in/drive_his1675.py; JIT=$Y/jit_prof_his; DIT=$Y/dit-his
  else
    # our tip as RULE-1672.md names it: task 1652's four switches and prompt reuse off, every other switch at the tree's default
    W=$WO; B=$BO; SRC=$Y/in/drive_ours1675.py; JIT=$T/cache/jit; DIT=$T/cache/dit
    SW=(MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0 MINIMAX_H3_PROMPT_REUSE=0 T1205_OPT=
      T1205_FIRST=flash T1205_LIGHTX2V=$T/models/lightx2v-h3-turbo/minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors
      T1205_ADAPTER=$T/models/lightx2v-h3-turbo/minimax_h3_hyperflow_8step_v1.0.safetensors)
    [ $a != d ] || SW[0]=MINIMAX_H3_DYNAMIC_LENGTH=1
    [ $a != p ] || JIT=$T/cache/jit_prof1675
  fi
  case $a in p|q)
    PLAN=$PLAN_P
    PEX=(TT_METAL_STREAMING_PROFILER=1 TT_METAL_STREAMING_PROFILER_FIFO_MB=$FIFO TT_METAL_STREAMING_PROFILER_OPS_CSV=$ROOT/ops.$JOB.csv
      T1675_PROF=$Y/in/prof1675.py T1675_PROF_STOP=audio T1675_PROF_CLOSE=$CLOSE_S)
    rm -f $ROOT/ops.$JOB.csv $ROOT/prof.$JOB.c*.json ;;
  esac
  DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t1205_${LABEL}_${JOB//-/_}.py
  cp $SRC $DRV || { ARC=6; return; }
  rm -f $ROOT/stopped $ROOT/done $STOPF
  t0=$(date +%s); l0=$(cut -d' ' -f1 /proc/loadavg)
  say "start arm $a of $JOB: label $LABEL, $left s to its deadline, tree $(cut -c1-12 $W/COMMIT), ${B##*/}, jit ${JIT##*/} ($(ls $JIT 2> /dev/null | wc -l) entries), ${PEX[*]:+profiler FIFO $FIFO MiB, close keeps $CLOSE_S s, }load $(cut -d' ' -f1-3 /proc/loadavg)"
  # env execs nice, nice execs python: $! is the driver itself (no `timeout` in between: its -k was a SIGKILL).
  # TT_METAL_KERNEL_PATH: neither build copy has models/; a tree's own kernels are in $W.
  env -i PATH=$T/venv/bin:/usr/local/bin:/usr/bin:/bin HOME=$T/home LANG=C.UTF-8 LD_LIBRARY_PATH=$B/build_Release/lib \
    TT_METAL_HOME=$B PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TMPDIR=$T/tmp/job TT_METAL_KERNEL_PATH=$W \
    PYTHONPATH=$W:$B/ttnn:$B/tools TT_METAL_CACHE=$JIT TT_DIT_CACHE_DIR=$DIT \
    MINIMAX_H3_MODEL_PATH=$T/models/minimax-h3 MINIMAX_H3_FLASH_PATH=$T/models/flash \
    T1205_ROOT=$ROOT T1205_LABEL=$LABEL T1205_CASES=$T/in/cases.json T1205_FRAME=$T/in/frames/ex4-first.png \
    T1205_END=$T/in/frames/ex4-last.png T1205_PLAN=$PLAN T1205_SHA=$(cat $W/COMMIT) T1205_DEADLINE=$DL \
    T1205_JOB=$JOB T1205_STOP_FILE=$STOPF ${SW[@]+"${SW[@]}"} ${PEX[@]+"${PEX[@]}"} \
    nice -n 5 \
    $T/venv/bin/python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider --timeout=$((left + 20)) \
    "$DRV" -k test_t1205 > $J/flash-$a.log 2>&1 &
  PID=$!
  stoploop $((DL + 25)) "arm $a's deadline in the budget of $BUDGET s"
  rm -f $DRV
  cat $J/flash-$a.log >> $ROOT/run.log
  passed=$(grep -acE '^=+ 1 (passed|skipped)' $J/flash-$a.log)
  grep -aE 'T1205 load|T1205 stopped|T1205 clip|T1205 warm|T1588 |T1675 prof' $J/flash-$a.log | tail -n 10 | cut -c1-240
  grep -aE 'T1675 prof' $J/flash-$a.log | cut -c1-240 >> $J/prof-ended.txt
  echo "$a $LABEL start=$t0 load1_start=$l0 end=$(date +%s) load1_end=$(cut -d' ' -f1 /proc/loadavg) rc=$rc passed=$passed" >> $J/arms.txt
  say "end arm $a of $JOB after $(($(date +%s) - t0)) s, rc $rc"
  case $a in p|q)
    say "profile files: $(cd $ROOT && ls -s prof.$JOB.c*.json ops.$JOB.csv 2> /dev/null | tr '\n' ' ')"
    if [ $rc = 0 ] && [ "$passed" -ge 1 ] && [ -s $ROOT/ops.$JOB.csv ] && grep -aq 'ended with Stop' $J/flash-$a.log; then
      say "DONE arm $a: op table $(wc -l < $ROOT/ops.$JOB.csv) rows, $(grep -ac 'ended with Stop' $J/flash-$a.log) clip(s) stopped at the audio start"; ARC=0; return
    fi ;;
  *)
    if [ $rc = 0 ] && [ "$passed" -ge 1 ] && [ -e $ROOT/done ]; then
      say "DONE arm $a: $(cd $ROOT && ls $LABEL-*.json 2> /dev/null | wc -l) clip records"; ARC=0; return
    fi ;;
  esac
  if [ $rc = 0 ] && [ "$passed" -ge 1 ]; then
    say "STOPPED arm $a on time: $(head -c 300 $ROOT/stopped 2> /dev/null | tr '\n' ' ')"; ARC=7; return
  fi
  say "FAILED arm $a rc $rc; first error lines, then the last 20 lines"; errs $J/flash-$a.log; tail -n 20 $J/flash-$a.log | cut -c1-300
  ARC=6
}
cd $O || exit 3
: > $J/arms.txt; rm -f $J/result $J/prof-ended.txt
say "start $JOB: arms $ARMS, n $NUM, budget $BUDGET s, load $(cut -d' ' -f1-3 /proc/loadavg), $(nproc) cpus"
OUT=0
closed() { local i; for i in 1 2 3 4 5 6 7 8 9 10; do [ -z "$(holders)" ] && break; nap 1; done; }   # the earlier arm's device close
case $ARMS in
p|q) arm $ARMS $END; OUT=$ARC ;;
op|opd)
  # o: load, warm-up and 3 timed clips in about 110 s; p: load 30 s, warm-up clip 60 s (profiled kernels in the
  # cache), steady clip 15 s, close up to 190 s; d only with 120 s left
  arm o $((START + 150)); OUT=$ARC
  if [ $ARC != 0 ] && [ $ARC != 7 ]; then say "arm p not started: arm o ended with $ARC"
  elif [ -n "$TERMED" ]; then say "arm p not started: a stop was asked"; OUT=7
  else
    closed; arm p $END; [ $ARC = 0 ] || OUT=$ARC
    if [ $ARMS = opd ] && { [ $ARC = 0 ] || [ $ARC = 7 ]; }; then
      if [ -n "$TERMED" ]; then say "arm d not started: a stop was asked"; OUT=7
      elif [ $((END - $(date +%s))) -lt 120 ]; then say "arm d not started: $((END - $(date +%s))) s left, under the 120 s it needs: no room in this job"
      else closed; arm d $END; say "arm d (optional) ended with $ARC"
      fi
    fi
  fi ;;
esac
say "end $JOB after $(($(date +%s) - START)) s, exit $OUT"
echo "rc=$OUT start=$START end=$(date +%s)" > $J/result   # the chain reads it back when its ssh was cut mid-job
exit $OUT
