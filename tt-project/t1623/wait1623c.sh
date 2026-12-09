#!/bin/bash
# wait1623c.sh: Step C's device job, model-free. Waits until blx04 takes a FastH3 job (fasth3-box-health passes and
# device-lint does not refuse: the broker is out of recovery and no job of another owner waits), then runs
# chain1623c.sh once (one broker job of at most 600 s, preemptable: the ops dump of the attention half, base arm,
# forward 0, seed 42). A refused submit (chain exit 12) goes back to waiting. After a complete dump it runs
# post1623c.sh (subset on blx04 under fasth3-cpu, copy to f201, the CPU replay there), when that file exists.
#   FASTH3_BLX04_REASON="<why>" ttp detach wait1623c --idle-ok "waits on the blx04 broker" -- \
#     bash tt-project/t1623/wait1623c.sh [<blocks, default 0,24>] [<cap of the wait in s, default 9000>]
# Exit: 0 dump complete (post1623c's own code in $Q8/post1623c.rc), 75 blx04 did not take the job within the cap,
# else the chain's code (6 test failed, 13 input check, 99 device fault lines).
set -u
P=/home/smarton/fasth3/tt-metal/tt-project; D=$P/t1623; Q8=/home/smarton/fasth3/data/t1623; R=$P/harness
SHA=632e733c626087492d717b6d6af0542bfe0d98a1; LABEL=flashorefpops; INSIDE=${1:-0,24}; CAP=${2:-9000}
LOG=$Q8/wait1623c.log
: "${FASTH3_BLX04_REASON:?set FASTH3_BLX04_REASON}"; export FASTH3_BLX04_REASON
say() { echo "wait1623c $(TZ=America/Toronto date '+%H:%M:%S EST'): $*" | tee -a $LOG; }
cd /home/smarton/fasth3/tt-metal || exit 2
t0=$(date +%s); last=; crc=75
while :; do
  h=$($R/bin/fasth3-box-health blx04 2>&1); hrc=$?
  if [ $hrc = 0 ]; then
    l=$($R/templates/device-lint.sh g15blx04 --workdir $Q8 --env $P/t636/env636.yaml --timeout 600 t1623 \
      bash $D/run1623c.sh $SHA $LABEL 550 "$INSIDE" - 2>&1); lrc=$?
    why="lint rc $lrc: $(echo "$l" | tail -n 1 | cut -c1-160)"
  else
    lrc=75; why="health: $(echo "$h" | head -n 1 | cut -c1-160)"
  fi
  if [ $hrc = 0 ] && [ $lrc = 0 ]; then
    say "blx04 takes the job after $(($(date +%s) - t0)) s: chain starts"
    bash $D/chain1623c.sh opsC $LABEL "$INSIDE" - 1; crc=$?
    [ $crc = 12 ] || break
    why="chain exit 12 (submit refused)"
  elif [ $lrc != 0 ] && [ $lrc != 75 ] && [ $hrc = 0 ]; then
    say "device-lint refuses for good (rc $lrc): $(echo "$l" | tail -n 3 | tr '\n' ' ' | cut -c1-400)"; exit 13
  fi
  [ "$why" = "$last" ] || { echo "$(TZ=America/Toronto date '+%H:%M:%S EST') waiting: $why" >> $LOG; last=$why; }
  [ $(($(date +%s) - t0)) -lt "$CAP" ] || { say "blx04 did not take the job within $CAP s: $why"; exit 75; }
  sleep 60
done
say "chain ended with $crc"
[ $crc = 0 ] || exit $crc
if [ -f $D/post1623c.sh ]; then
  bash $D/post1623c.sh >> $Q8/post1623c.log 2>&1; prc=$?
  echo $prc > $Q8/post1623c.rc; say "post1623c ended with $prc"
fi
exit 0
