#!/bin/bash
# rewatch6367.sh HOST SCENE SEED CPUS_ALONE CPUS_SHARED LOOP_THREADS: on the project host, detached. Order 6367
# (2026-12-15): an author render on a box that may restart (broker upgrade, a power cycle) starts again by itself.
# Every 120 s one look at the box: DONE -> leave; an empty stop file in the rig folder -> no start; no answer or no
# rig folder (raid not mounted yet) -> wait; the render, its chain or its job alive -> nothing. None alive on two
# looks in a row -> start it again (chain1895a.sh: it goes on from the newest saved forward and block state), with
# CPUS_ALONE when no other render of ours runs on the box, else CPUS_SHARED; 15 threads up to the loop's first input
# (what the saved forwards were made with), LOOP_THREADS from there. Never a second copy: the look counts the render,
# chain and job by their command lines, and job1895a.sh itself refuses CPUs a render of ours is pinned to.
# A line per start in state/<case>/RESTARTS; 10 min pause after a start; after 8 starts it gives up (rc 6).
# Leaves on state/<case>/rewatch.stop or at DONE, and then writes state/<case>/rewatch.done (the probe wakes on a
# waiter that has ended without it).
set -uo pipefail
H=$1; SCENE=$2; SEED=$3; ALONE=$4; SHARED=$5; LOOP=$6
ROOT=/home/smarton/fasth3/tt-metal; TTP=$ROOT/tt-project/harness/bin/ttp
T=/mnt/raid/smarton/fasth3-t1895; C=$SCENE-s$SEED; D=$T/ref-$C; S=/home/smarton/fasth3/data/t1895-author/state/$C
SSH="ssh -o BatchMode=yes -o ConnectTimeout=12"
say() { echo "[rewatch $C@$H $(date -u +%FT%TZ)] $*"; }
case $H in yyz2-d26u08) rsh() { timeout 60 $SSH $H "$@" < /dev/null; }; det() { "$@"; };;
           *) rsh() { timeout 200 $TTP lock --cpu $H -- $SSH $H "$@" < /dev/null; }; det() { timeout 290 $TTP lock --cpu $H -- "$@"; };; esac
LOOK='D=$1; T=${D%/*}; n=0; o=0; [ -d $D ] || { echo NODIR; exit 0; }; [ -e $D/DONE ] && { echo DONE; exit 0; }; [ -e $T/stop ] && [ ! -s $T/stop ] && { echo STOPFILE; exit 0; }; for c in /proc/[0-9]*/cmdline; do [ -O ${c%/cmdline} ] || continue; l=$(tr "\0" " " < $c 2>/dev/null) || continue; case "$l" in *"ref1517.py"" flash "*"--out $D "*|*"chain1895a.sh $2 $3"*|*"job1895a.sh $2 $3"*) n=$((n+1));; *"ref1517.py"" flash "*) o=$((o+1));; esac; done; echo "LOOK $n $o $(uptime -s | tr " " T)"'
mkdir -p $S; none=0; last=""; pinned=""
while :; do
  [ -e $S/rewatch.stop ] && { say "rewatch.stop: leaving"; touch $S/rewatch.done; exit 0; }
  a=$(rsh "bash -c '$LOOK' _ $D $SCENE $SEED" 2>/dev/null | grep -E '^(DONE|STOPFILE|NODIR|LOOK [0-9]+ [0-9]+ )' | tail -1)
  set -- $a; k=${1:-SILENT}
  [ "$k" = "$last" ] || { say "look: ${a:-no answer}"; last=$k; }
  case $k in
    DONE) say "DONE on $H: leaving"; touch $S/rewatch.done; exit 0;;
    LOOK) if [ "$2" -gt 0 ]; then none=0; last="LOOK-alive"
            # REPIN=1: once no other render of ours runs on the box, the render gets CPUS_ALONE (taskset on our own pid)
            if [ "${REPIN:-0}" = 1 ] && [ "$3" = 0 ] && [ "$ALONE" != "$SHARED" ] && [ -z "$pinned" ]; then
              pin=$(rsh "p=\$(cat $D/pid 2>/dev/null); [ -n \"\$p\" ] && tr '\\0' ' ' < /proc/\$p/cmdline 2>/dev/null | grep -q 'ref1517.py flash .*--out $D ' && taskset -a -cp $ALONE \$p > /dev/null && taskset -cp \$p" 2>/dev/null | tail -1)
              case "$pin" in *"affinity list"*) pinned=1; say "no other render of ours on $H: $pin"; echo "$(TZ=America/Los_Angeles date '+%H:%M:%S PST %m-%d') $pin" >> $S/REPIN;; esac
            fi
          else none=$((none+1)); last="LOOK-none"; say "no render alive (look $none; other renders of ours there: $3; up since $4)"; fi;;
    *) none=0;;
  esac
  if [ $none -ge 2 ]; then
    n=$(( $(wc -l < $S/RESTARTS 2>/dev/null || echo 0) + 1 ))
    [ $n -le 8 ] || { say "STOP: 8 starts used up; giving up"; exit 6; }
    [ "$3" -gt 0 ] && cpus=$SHARED || cpus=$ALONE
    name=ref-$C-r$n
    out=$(det $TTP detach --remote $H --dir $T/detach $name -- env CPUS=$cpus THREADS=15 LOOP_THREADS=$LOOP bash $T/bin/chain1895a.sh $SCENE $SEED < /dev/null 2>&1 | tr '\n' ' ' | cut -c1-300)
    echo "$(TZ=America/Los_Angeles date '+%H:%M:%S PST %m-%d') start $n as $name on $H, CPUS $cpus, 15 threads then $LOOP (box up since $4): $out" >> $S/RESTARTS
    say "start $n as $name (CPUS $cpus): $out"
    none=0; pinned=""; [ "$cpus" = "$ALONE" ] && pinned=1; sleep 600; continue
  fi
  sleep 120
done
