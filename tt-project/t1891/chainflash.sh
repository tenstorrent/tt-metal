#!/bin/bash
# t1891: the Flash matched clip, three broker jobs of one arm each, after the fix's own chain (chainfix.sh) is done.
# fA = boff (the base tree, split off), fB = off (the fix tree, split off), fC = on1 (the fix tree, split on by key).
# fB compares with fA's dump, fC with fA's and fB's. Stops at the first job that is not clean; nothing more is sent
# then. A tag whose rc file exists is not sent again. Task 1908's device jobs go first (order o939).
# usage: chainflash.sh <the log of chain t1891-fix3>
set -u
MAIN=${1:?the log of the main chain}
K=/home/smarton/fasth3/tt-metal/tt-project/harness/templates/broker-box/send.sh
L=/mnt/raid/smarton/fasth3-d30u08; B=$L/build-a29b7b89691c
BASE=$L/t1891/tree-c1386094baad; FIX=$L/t1891/tree-07f7fdc43340
KEYS="TT_DIT_WARM_BUILD_ONLY=1,TT_METAL_KERNEL_PREWARM=1,TT_DIT_CACHE_VERIFY=1,TT_METAL_DISPATCH_TIMEOUT_COMMAND_TO_EXECUTE=$L/t1891/bin/triage1891.sh,T1891_MESH=line"
box() { timeout 30 ssh -o BatchMode=yes -o ConnectTimeout=12 yyz2-d30u08 "$1" 2> /dev/null; }
rc() { box "cat $L/t1891/rc/$1"; }
wait1908() { # task 1908 goes first (message id 6005: it should not wait in the queue): send only after two reads
  # 40 s apart show no job of its kit folder running or waiting, so its chain has time to send its next job
  # (broker job 320 of this chain went in between two of its jobs and its job c2 waited 8 minutes)
  local i r clear=0
  for i in $(seq 1 360); do
    timeout 30 ssh -o BatchMode=yes -o ConnectTimeout=12 yyz2-d30u08 \
      "tt-device-mcp status 1 2>/dev/null | sed -n '/^RUNNING/,/^RECENT/p' | grep -q '/t1908/'"; r=$?
    if [ $r = 0 ]; then
      [ $clear = 0 ] && [ "$i" = 1 ] && echo "CHAINFLASH wait: a task 1908 job runs or waits (order o939)"; clear=0; sleep 20
    elif [ $r = 1 ]; then
      clear=$((clear + 1)); [ $clear -ge 2 ] && return 0; sleep 40
    else # the queue was not read (ssh): not a clear read
      clear=0; sleep 20
    fi
  done
}
job() { # <tag> <tree> <sha12> <arm> <arm's label> <dumps to compare with or -> <title>; sets OK to the tag that ended clean
  local r t i keys=$KEYS
  [ "$6" = - ] || keys="$keys,T1891_CMP=$6"
  for i in "" r2 r3; do
    t=$1$i
    if [ -n "$(rc "$t")" ]; then echo "CHAINFLASH $t: already ran, not sent again"; else
      wait1908
      BROKER_BOX_QUIET=1 "$K" run yyz2-d30u08 1891 "$t" 570 "$7" -- env "T1891_KEYS=$keys" bash $L/t1891/bin/job1891f.sh "$2" "$3" $B "$4"
      echo "CHAINFLASH $t send rc $?"
    fi
    r=$(rc "$t")
    echo "CHAINFLASH $t rc: ${r:-unread}, at $(TZ=America/Los_Angeles date +%H:%M) PST"
    box "grep -h -E '\"kind\": \"(clip|compare|hang|error)\"' $L/t1891/out/$t/rows.jsonl | cut -c1-1500"
    if [ "${r%% *}" = 0 ] && box "test -e $L/t1891/out/$t/done-$5"; then OK=$t; return 0; fi
    # only a job the script itself stopped on time goes again: a cold kernel cache (cold-<arm>) or a stop by the broker
    [ "${r%% *}" = 7 ] && box "test -e $L/t1891/out/$t/cold-$5 -o -e $L/t1891/out/$t/stop" || { echo "CHAINFLASH stop: $t is not clean, nothing more is sent"; exit 0; }
    echo "CHAINFLASH $t was stopped on time before its clip (a cold kernel cache or a stop): the same job goes again"
  done
  echo "CHAINFLASH stop: $1 did not end in 3 jobs, nothing more is sent"; exit 0
}
for i in $(seq 1 480); do
  grep -q "^CHAINFIX done" "$MAIN" && break
  grep -q "^CHAINFIX stop" "$MAIN" && { echo "CHAINFLASH: the fix's chain stopped on a job that is not clean; no Flash job is sent"; exit 0; }
  [ -e "${MAIN%.log}.rc" ] && { echo "CHAINFLASH: the fix's chain ended without its done line; no Flash job is sent"; exit 0; }
  sleep 30
done
grep -q "^CHAINFIX done" "$MAIN" || { echo "CHAINFLASH: the fix's chain is not done after 4 h; no Flash job is sent"; exit 0; }
job fA $BASE c1386094baad boff boff - "t1891 fA: Flash first + last + voice, the base tree, split off: the reference dump"; A=$OK
job fB $FIX 07f7fdc43340 off off $L/t1891/out/$A/dump-boff "t1891 fB: Flash first + last + voice, the halo row fix, split off, against the base tree's dump"; F=$OK
job fC $FIX 07f7fdc43340 on1 on $L/t1891/out/$A/dump-boff:$L/t1891/out/$F/dump-off "t1891 fC: Flash first + last + voice, the halo row fix, split on by key, against both split-off dumps"
echo "CHAINFLASH done (dumps: base $A, fix off $F, fix on $OK)"
