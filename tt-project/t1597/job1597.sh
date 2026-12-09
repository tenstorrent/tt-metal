#!/bin/bash
# t1597, box side (f201 = om-f2-gbh01, TYO2): one FastH3 device job. On this box only a job of its broker may open a
# chip, so the flash mode is sent as a broker job (from blx04, under `ttp lock f201`, by chain1597.sh):
#   tt-device-mcp run-bg -w /home/smarton/fasth3-f201 -t <budget + 30, at most 600> --preemptable \
#     "/home/smarton/fasth3-f201/bin/job1597.sh flash <tag> <budget s, 150..570> <label> <plan> [<file under tasks/>]"
#   job1597.sh chips      (plain ssh; read only, opens no chip: CHIPS <n> of 32; exit 9 under 32)
#   job1597.sh holders    (plain ssh; read only: who has a chip open)
# No reset, no chip write, no sudo, and the broker's own variables (device masking among them) stay as the broker set
# them. 570 s at most: the driver stops at its deadline, a stop (a signal to this body, `stop <tag>` or the
# budget) goes to the driver as its stop file, SIGTERM follows 4 s later, a stack dump (SIGUSR1) at 8 s, never SIGKILL
# (t1658: the stop path of commit 610bb9728a6a). The body waits for the driver's own device close; only this job's
# own driver, and by `stop` its own job body, is ever signalled, by pid.
# The verdict goes to jobs/<tag>/result (DONE, STOPPED = send it again, REFUSED <why>, FAILED). The exit
# code is 0 for all but FAILED (6), so the broker runs its check only after a job that failed with chips open.
set -uo pipefail
MODE=${1:?flash, stop, chips or holders}; JOB=${2:-x}; BUDGET=${3:-570}; LABEL=${4:-flashon-f201}; PLAN=${5:-wex4s-n243-f6-e-s44,ex4s-n243-f6-e-s44}; MORE=${6:-}
T=/home/smarton/fasth3-f201; W=$T/tree-ba296b215de6; B=$T/build-f1d42f712847; O=$T/out
START=$(date +%s)
say() { echo "job1597 $(TZ=America/Toronto date '+%H:%M:%S EST'): $*"; }
ms() { echo $(($(date +%s%N) / 1000000)); }
caught() {  # caught <pid> <mask>: does the driver catch that signal now (SigCgt of /proc/<pid>/status)? An uncaught one would kill it.
  local c; c=$(awk '/^SigCgt/ {print $2}' /proc/$1/status 2> /dev/null)
  [ -n "$c" ] && [ $((0x$c & $2)) != 0 ]
}
nap() { sleep $1 & wait $!; }   # a trapped signal ends the wait at once: the broker's SIGTERM is seen without delay
[ "$(hostname -s | tr A-Z a-z)" = om-f2-gbh01 ] || { echo "job1597: this is $(hostname -s), not f201"; exit 2; }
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
chips() {  # read only, opens nothing: Blackhole PCI functions (vendor 1e52), device nodes, and the chips whose
  # firmware answers the driver (sysfs tt_fw_bundle_ver; "No data available" after a failed reset); the smallest count
  local a b c=0 f
  a=$(grep -l 0x1e52 /sys/bus/pci/devices/*/vendor 2> /dev/null | wc -l); b=$(ls /dev/tenstorrent 2> /dev/null | grep -c '^[0-9]')
  for f in /sys/class/tenstorrent/tenstorrent*/tt_fw_bundle_ver; do [ -n "$(cat "$f" 2> /dev/null)" ] && c=$((c + 1)); done
  CH_PCI=$a; CH_DEV=$b; CH_FW=$c; [ $b -lt $a ] && a=$b; [ $c -lt $a ] && a=$c; echo $a
}
if [ $MODE = chips ]; then
  n=$(chips); chips > /dev/null
  slow=$(for v in $(grep -l 0x1e52 /sys/bus/pci/devices/*/vendor); do d=${v%/vendor}; echo "$(cat $d/current_link_speed 2> /dev/null | cut -d' ' -f1)x$(cat $d/current_link_width 2> /dev/null)"; done | sort | uniq -c | tr -s ' ' | tr '\n' ';')
  say "CHIPS $n of 32 (PCI $CH_PCI, device nodes $CH_DEV, firmware answers on $CH_FW; links$slow), load $(cut -d' ' -f1 /proc/loadavg)"
  H=$(holders); echo "${H:-holders: none}" | head -n 8
  [ "$n" -ge 32 ] && exit 0 || exit 9
fi
if [ $MODE = holders ]; then
  H=$(holders); echo "${H:-holders: none}" | head -n 8
  say "chips $(ls /dev/tenstorrent | grep -c '^[0-9]'), load $(cut -d' ' -f1-3 /proc/loadavg), DONE $(ls $T | grep '^DONE-' | tr '\n' ' ')"
  exit 0
fi
if [ $MODE = stop ]; then  # the caller's stop: SIGTERM to that job's body only; its loop below stops the driver
  case $JOB in ''|*[!A-Za-z0-9_-]*) echo "job tag: letters, digits, _ and - only"; exit 2 ;; esac
  p=$(cat $T/jobs/$JOB/pid 2> /dev/null); case $p in ''|*[!0-9]*) say "stop $JOB: no such job"; exit 3 ;; esac
  c=$( { tr '\0' ' ' < /proc/$p/cmdline; } 2> /dev/null)
  case $c in *"${0##*/} flash $JOB "*) ;; *) say "stop $JOB: not running (pid $p is not that job)"; exit 3 ;; esac
  kill -TERM $p || exit 3
  say "stop $JOB: SIGTERM to its job body, pid $p; it ends once its driver has closed the device"; exit 0
fi
[ $MODE = flash ] || { echo "flash, stop, chips or holders"; exit 2; }
case $JOB in ''|*[!A-Za-z0-9_-]*) echo "job tag: letters, digits, _ and - only"; exit 2 ;; esac
case $BUDGET in ''|*[!0-9]*) echo "budget in seconds"; exit 2 ;; esac
[ "$BUDGET" -ge 150 ] && [ "$BUDGET" -le 570 ] || { echo "budget 150..570 s, never more"; exit 2; }
case $LABEL in ''|*[!a-z0-9-]*) echo "label: a-z, 0-9 and -"; exit 2 ;; esac
case $PLAN in ''|*[!a-z0-9,-]*) echo "plan: tokens of a-z, 0-9 and -, joined by commas"; exit 2 ;; esac
case $MORE in *..*|/*|*[!A-Za-z0-9_./-]*) echo "more: a file under $T/tasks"; exit 2 ;; esac
J=$T/jobs/$JOB; ROOT=$O/$LABEL
mkdir -p $J $ROOT $T/home $T/tmp/job $T/cache/jit $T/cache/dit || exit 3
rm -f $J/result
fin() { echo "$1" > $J/result; say "RESULT $1"; exit "$2"; }   # fin <verdict line> <exit code>
for f in DONE-small DONE-tree DONE-build DONE-venv DONE-check DONE-flash DONE-base DONE-transformer in/drive_flash.py in/cases.json \
  in/frames/ex4-first.png in/frames/ex4-last.png models/minimax-h3/model_index.json models/flash/fl2va_bf16/config.json; do
  [ -e $T/$f ] || { say "missing: $f; nothing opened"; fin "REFUSED missing $f" 0; }
done
grep -q '# READY1205' $T/in/drive_flash.py || { say "the driver copy is not whole"; fin "REFUSED driver" 0; }
EXTRA=()
if [ -n "$MORE" ]; then
  [ -f $T/tasks/$MORE ] || { say "missing: tasks/$MORE"; fin "REFUSED missing tasks/$MORE" 0; }
  while IFS= read -r l; do case $l in [A-Z]*=*) EXTRA+=("$l") ;; esac; done < $T/tasks/$MORE
fi
# another task's driver of the same family (the same T1205_ switches, stop file and marks; task 1668's knows the
# canvas token and seeds to 53): a line T1597_DRIVER=drive_flash<digits>.py in the tasks/ file, the file under in/
SRC=$T/in/drive_flash.py
for l in "${EXTRA[@]}"; do case $l in T1597_DRIVER=*)
  v=${l#T1597_DRIVER=}
  case $v in *[!a-z0-9_.]*) say "driver name: $v"; fin "REFUSED driver name" 0 ;; drive_flash[0-9]*.py) SRC=$T/in/$v ;; *) say "driver name: $v"; fin "REFUSED driver name" 0 ;; esac ;;
esac; done
grep -q '# READY1205' $SRC 2> /dev/null || { say "the driver ${SRC##*/} is missing or not whole"; fin "REFUSED driver ${SRC##*/}" 0; }
# another commit's Python tree on the same build (stage1597.sh tree <commit>): a line T1597_TREE=tree-<12 hex> in the tasks/ file
for l in "${EXTRA[@]}"; do case $l in T1597_TREE=tree-[0-9a-f]*) W=$T/${l#T1597_TREE=} ;; esac; done
[ -s $W/COMMIT ] || { say "no checkout $W"; fin "REFUSED no tree $W" 0; }
# a tree whose commit needs a build of its own names it: a line T1597_BUILD=build-<12 hex> in the tasks/ file
for l in "${EXTRA[@]}"; do case $l in T1597_BUILD=build-[0-9a-f]*) B=$T/${l#T1597_BUILD=} ;; esac; done
[ -d $B/build_Release/lib ] || { say "no build $B"; fin "REFUSED no build $B" 0; }
n=$(chips); [ "$n" -ge 32 ] || { say "CHIPS $n of 32: no device job (told to Quad, never reset by us); nothing opened"; fin "REFUSED chips $n of 32" 0; }
exec 9> $T/job.lock
flock -n 9 || { say "another FastH3 job holds $T/job.lock; nothing opened"; fin "REFUSED busy job.lock" 0; }
H=$(holders)
if [ -n "$H" ]; then say "not started, the chips are held:"; echo "$H" | head -n 8; fin "REFUSED busy chips held" 0; fi
DL=$((START + BUDGET - 30))
DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t1205_${LABEL//-/_}_${JOB//-/_}.py
cp $SRC $DRV || fin "REFUSED no driver copy" 0
cd $O || fin "REFUSED no out folder" 0
rm -f $ROOT/stopped $ROOT/done
left=$((DL - $(date +%s)))
say "start $JOB: label $LABEL, plan $PLAN, $left s to the deadline, tree $(cut -c1-12 $W/COMMIT), load $(cut -d' ' -f1 /proc/loadavg), broker job ${TT_DEVICE_MCP_JOB_TAG:-none}"
STOPF=$J/stop; rm -f $STOPF; echo $$ > $J/pid
# SIGPIPE caught (children keep the default): with the caller's ssh gone this body still waits for the driver and cleans up.
TERMED=; trap 'TERMED=1' TERM HUP INT; trap ':' PIPE
# nice execs python: $! is the driver itself (no `timeout` in between: its -k was a SIGKILL).
# the model's switches start from a clean slate (whatever the broker's environment carries), then this job's own
for v in $(compgen -e | grep -E '^(MINIMAX_H3_|H3_|T1[0-9][0-9][0-9]_|LTX_|TT_DIT_)|^(CI|SLURM_JOB_ID|PYTHONPATH|PYTHONHOME|VIRTUAL_ENV)$'); do unset "$v"; done
# TT_METAL_KERNEL_PATH: the build copy has no models/, the tree's own kernels (models/tt_dit/.../kernels/*.cpp) are in $W
# (job 462, b1e, failed on aa_snake_reader.cpp without it; the same fix as t1588's)
export PATH=$T/venv/bin:/usr/local/bin:/usr/bin:/bin HOME=$T/home TMPDIR=$T/tmp/job LANG=C.UTF-8 \
  LD_LIBRARY_PATH=$B/build_Release/lib TT_METAL_HOME=$B TT_METAL_KERNEL_PATH=$W PYTHONPATH=$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 \
  HF_HUB_OFFLINE=1 TT_METAL_CACHE=$T/cache/jit TT_DIT_CACHE_DIR=$T/cache/dit \
  MINIMAX_H3_MODEL_PATH=$T/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 \
  MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 MINIMAX_H3_FLASH_PATH=$T/models/flash MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0 \
  T1205_ROOT=$ROOT T1205_LABEL=$LABEL T1205_CASES=$T/in/cases.json T1205_FRAME=$T/in/frames/ex4-first.png \
  T1205_END=$T/in/frames/ex4-last.png T1205_PLAN=$PLAN T1205_OPT= T1205_SHA=$(cat $W/COMMIT) T1205_DEADLINE=$DL \
  T1205_JOB=$JOB T1205_FIRST=flash T1205_STOP_FILE=$STOPF \
  T1205_LIGHTX2V=$T/models/lightx2v-h3-turbo/minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors \
  T1205_ADAPTER=$T/models/lightx2v-h3-turbo/minimax_h3_hyperflow_8step_v1.0.safetensors
for l in "${EXTRA[@]}"; do export "$l"; done
nice -n 5 $T/venv/bin/python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider --timeout=$((left + 20)) \
  "$DRV" -k test_t1205 > $J/flash.log 2>&1 &
PID=$!
# a line every 20 s while the driver runs: the broker reaps a job that stays silent as hung
( while kill -0 $PID 2> /dev/null; do sleep 20; echo "job1597 at $(($(date +%s) - START)) s: $(grep -a 'T1205 \|T1597 ' $J/flash.log | tail -n 1 | cut -c1-150)"; done ) 9>&- &
# Stop path: the stop goes to the driver as a stop file, which it takes without a kernel signal; SIGTERM follows
# after 4 s, a stack dump (SIGUSR1) after 8 s. This body never sends SIGKILL: the driver closes the device itself
# and this body waits for that close, however long it takes (nobody may reset this box for us).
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
cat $J/flash.log >> $ROOT/run.log
passed=$(grep -acE '^=+ 1 passed' $J/flash.log)
# a stop that was there before the device open: the driver's gate skips the test, the device was never opened
skipped=0; if grep -aqF 'T1205 stopped before the device open' $J/flash.log; then skipped=$(grep -acE '^=+ 1 skipped' $J/flash.log); fi
grep -aE 'T1205 load|T1205 stop|T1205 gate|T1205 body|T1205 clip|T1205 warm|T1597 ' $J/flash.log | tail -n 12 | cut -c1-240
tail -n 40 $ROOT/setup.jsonl 2> /dev/null | grep -a "\"$JOB\"" | grep -aE 'leaf built|build stopped' | cut -c1-300
errs() { grep -anE 'Error|Traceback|FAILED|TT_FATAL|TT_THROW|refus' $J/flash.log | head -n 3 | cut -c1-300; }
say "end $JOB after $(($(date +%s) - START)) s, rc $rc, load $(cut -d' ' -f1 /proc/loadavg)"
if [ $rc = 0 ] && [ $((passed + skipped)) -ge 1 ] && [ -e $ROOT/done ]; then
  say "DONE flash: $(cd $ROOT && ls $LABEL-*.json 2> /dev/null | tr '\n' ' ')"; fin DONE 0
fi
if [ $rc = 0 ] && [ $((passed + skipped)) -ge 1 ]; then
  say "STOPPED on time (rc $rc), send it again: ${WHY:+$WHY; }$(head -c 300 $ROOT/stopped 2> /dev/null | tr '\n' ' ')"; fin STOPPED 0
fi
say "FAILED rc $rc${WHY:+ (after: $WHY)}; first error lines, then the last 20 lines"; errs; tail -n 20 $J/flash.log | cut -c1-300
fin "FAILED rc $rc" 6
