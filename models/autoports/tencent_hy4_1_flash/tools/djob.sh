#!/bin/bash
# djob.sh [-t timeout_s] [-w no_output_watchdog_s] [-n name] -- cmd...
# One device job at a time (flock), a timeout, an output watchdog, tt-smi reset only after an unclean exit.
# Log line per job in $WORK/jobs/jobs.tsv: start, end, seconds, rc, commit, name, command.
CK=/home/ttuser/bringup-hy41-opus56/tt-metal; WORK=/home/ttuser/bringup-hy41-opus56/work
SMI=/home/ttuser/.tenstorrent-venv/bin/tt-smi  # not on PATH on this host
T=600; W=240; N=job
while [ $# -gt 0 ]; do case $1 in -t) T=$2; shift 2;; -w) W=$2; shift 2;; -n) N=$2; shift 2;; --) shift; break;; *) break;; esac; done
cd $CK; source python_env/bin/activate
export TT_METAL_HOME=$CK PYTHONPATH=$CK${PYTHONPATH:+:$PYTHONPATH} ARCH_NAME=blackhole
export TT_METAL_CACHE=${TT_METAL_CACHE:-/home/ttuser/bringup-hy41-opus56/.cache/tt-metal-cache}
LOG=$WORK/logs/$(date -u +%m%d_%H%M%S)_$N.log; [ -e "$LOG" ] && LOG=${LOG%.log}.$$.log; : >"$LOG"  # two jobs queued in the same second
exec 9>$WORK/jobs/device.lock
# The queue: a ticket per waiting job, class.arrival.pid, taken in that order. Class 0: DJOB_FIRST=1 (for the job the most work
# depends on; not for routine runs), and every job that has waited 15 minutes. Class 1: the others.
# DJOB_FIRST=now: before all that wait (the search for a defect that everything else waits for).
Q=$WORK/jobs/queue; mkdir -p "$Q"; TICKET=$Q/$([ -n "$DJOB_FIRST" ] && echo 0 || echo 1).$(( $(date +%s%N) - $([ "$DJOB_FIRST" = now ] && echo 86400000000000 || echo 0) )).$$
: >"$TICKET"; trap 'rm -f "$TICKET"' EXIT
head_of_queue() {  # -> the pid whose turn it is
  local f b c t p old=$(( ($(date +%s) - 900) * 1000000000 ))
  for f in "$Q"/*; do
    b=${f##*/}; c=${b%%.*}; p=${b##*.}; t=${b#*.}; t=${t%.*}
    kill -0 "$p" 2>/dev/null || { rm -f "$f"; continue; }
    [ "$t" -lt "$old" ] && c=0
    echo "$c $t $p"
  done | sort -k1,1n -k2,2n | head -1 | cut -d' ' -f3
}
while :; do
  [ "$(head_of_queue)" = $$ ] || { sleep 1; continue; }
  flock 9
  [ "$(head_of_queue)" = $$ ] && break  # nobody with precedence came meanwhile
  flock -u 9
done
rm -f "$TICKET"
if lsof /dev/tenstorrent/* >/dev/null 2>&1; then echo "djob: boards busy with a process outside the queue:"; lsof /dev/tenstorrent/* | head -5; exit 97; fi
# Jobs from a frozen copy (work/snap/*, work/builds/*) all run from one path: tt-metal's kernel cache has the path in its key, but
# compares the files' contents, so only kernels that changed are compiled again. A copy, not a link: the cache keeps the paths of
# the files it depends on, and behind a link those could be an older snapshot's. Only the job that has the boards uses it.
ORIG="$*"; SNAP=$(printf '%s\n' "$@" | grep -oE "$WORK/(snap|builds)/[^/: \"']+" | head -1); CUR=$WORK/snap/cur
if [ -n "$SNAP" ] && [ "$SNAP" != "$CUR" ] && [ -d "$SNAP/models" ]; then
  rm -rf "$CUR" && cp -a "$SNAP" "$CUR" && { A=(); for a in "$@"; do A+=("${a//"$SNAP"/$CUR}"); done; set -- "${A[@]}"; echo "djob: $SNAP runs as $CUR"; }
fi
S=$(date +%s); echo "djob[$N] start $(date -u +%FT%TZ) log $LOG"
setsid "$@" >"$LOG" 2>&1 9>&- &
P=$!; RC=; WHY=
trap 'kill -TERM -- -$P 2>/dev/null; WHY=signal' TERM INT
while kill -0 $P 2>/dev/null; do
  sleep 1; NOW=$(date +%s)
  if [ $((NOW-S)) -gt $T ]; then WHY=timeout; fi
  if [ $((NOW-$(stat -c %Y "$LOG"))) -gt $W ]; then WHY=watchdog; fi
  if [ -n "$WHY" ]; then
    echo "djob: $WHY, killing" | tee -a "$LOG"
    [ $WHY = watchdog ] && [ -n "$DJOB_TRIAGE" ] && timeout 90 python tools/triage/triage.py >"$LOG.triage" 2>&1
    kill -TERM -- -$P 2>/dev/null; sleep 4; kill -KILL -- -$P 2>/dev/null; break
  fi
done
wait $P; RC=$?; [ -n "$WHY" ] && RC=124
E=$(date +%s)
# a kernel that does not compile never ran: if the process then exited by itself (it closed the devices), no reset
NOTRUN=; [ $RC -eq 1 ] && grep -qE "(trisc|brisc|ncrisc)[0-9]* build failed|: error: " "$LOG" && ! grep -qE "device timeout|hang|TT_FATAL" "$LOG" && NOTRUN=1
[ -n "$NOTRUN" ] && echo "djob: kernel compile error, no reset"
if [ $RC -ne 0 ] && [ -z "$NOTRUN" ] && { [ $RC -ge 124 ] || grep -qE "TT_THROW|TT_FATAL|critical" "$LOG"; }; then
  echo "djob: unclean exit rc=$RC, reset"; sleep 1
  OK=
  for TRY in 1 2 3; do  # a chip may not come back on the PCIe bus the first time
    "$SMI" -r >>"$LOG.reset" 2>&1; sleep 60
    if ! tail -40 "$LOG.reset" | grep -q "Error when re-initializing" && [ "$(timeout 40 "$SMI" -s 2>/dev/null | grep -c '"board_type"')" -ge 4 ]; then OK=1; break; fi
    echo "djob: reset $TRY did not bring back all chips, see $LOG.reset"; : >"$LOG.reset.$TRY"; echo "=== try $TRY failed" >>"$LOG.reset"; for i in $(seq 45); do echo >>"$LOG.reset"; done
  done
  [ -n "$OK" ] && echo "djob: reset ok" || echo "djob: RESET FAILED 3 times"
fi
printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$(date -u -d @$S +%FT%TZ)" "$(date -u -d @$E +%FT%TZ)" $((E-S)) $RC "$(git rev-parse --short HEAD)" "$N" "$ORIG" >> $WORK/jobs/jobs.tsv
echo "djob[$N] rc=$RC $((E-S))s"; grep -vE "\| info |riscv-tt-elf|^In file included|^ +from " "$LOG" | tail -n ${DJOB_TAIL:-40} | cut -c1-400
exit $RC
