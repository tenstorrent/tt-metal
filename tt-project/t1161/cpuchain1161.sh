#!/bin/bash
# cpuchain1161.sh <run folder>
# The CPU arms of cpurun1161.sh, one at a time: t-bf16, merged, then own once the device chain has ended
# (<run folder>/chain1161.rc) and its own-arm dump is on disk. An arm refused for host memory (exit 75) is tried
# again every 10 min, 6 times. Launch: ttp detach --step none --idle-ok "waits on the blx04 broker" cpu1161c ...
set -u
RUN=$1
T=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t1161
arm() {
  local rc=0 try
  for try in 1 2 3 4 5 6; do
    bash $T/t1161/cpurun1161.sh "$@"; rc=$?
    [ $rc -eq 75 ] || break
    sleep 600
  done
  echo "cpuchain1161 $(TZ=America/Los_Angeles date '+%H:%M:%S PST'): arm $1 rc $rc"
  if [ -e $R/cpu-$1/forward00.pt ]; then
    $T/harness/bin/ttp progress report result --key cpu-$1 "$R/cpu-$1/forward00.pt on disk" || true
  fi
  return $rc
}
arm t-bf16
arm merged
while [ ! -e "$RUN/chain1161.rc" ]; do sleep 60; done
DUMP=$R/out/lx.d/lx.d-c4-s42-own.emb.pt
if [ -e $DUMP ]; then arm own $DUMP; else echo "cpuchain1161: no $DUMP: the own arm is not run"; fi
exit 0
