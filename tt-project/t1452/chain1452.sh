#!/bin/bash
# FastH3 task 1452: the remaining device jobs on yyz2-d35u08 as one detached chain, one job at a time.
#   chain1452.sh FIRST_BUILD_N [MAX_BUILDS, default 8] [BUDGET_S, at most 570]
# Build jobs b<N>, b<N+1>, ... until one says DONE build (rc 0), then the clip job c1 (c2, c3 if it stops on its time).
# Before each job: no stop file, the clock is before LAST_START, and both owners' files say yes (gate1452.sh; a no is
# read again each minute for up to 16 minutes). The job runs under the exclusive ttp lock and ends by itself;
# job1452e.sh looks for chip holders itself (rc 4). The chain stops at the first rc other than 7 (stopped on its
# time) or 0. It resets nothing and changes no setting. One start and one end note to Quad and tt-buddy per series.
# Stop it: `touch tt-project/t1452/chain.stop` (no further job starts) or `ttp detach --stop chain1452` (the running
# job ends too, within seconds, by its own TERM handling).
set -uo pipefail
cd /home/smarton/fasth3/tt-metal || exit 2
N=${1:?first build number}; MAXB=${2:-8}; BUDGET=${3:-570}
case "$N$MAXB$BUDGET" in *[!0-9]*) echo "numbers only"; exit 2 ;; esac
[ "$BUDGET" -ge 150 ] && [ "$BUDGET" -le 570 ] || { echo "budget 150..570 s, never more"; exit 2; }
P=tt-project/harness/bin; E=tt-project/t1452; T=/mnt/raid/smarton/fasth3-dev1452; BOX=yyz2-d35u08
LAST_START=${LAST_START:-1796701200}   # 19:40 PST 12-07: Quad's own run on the box starts at 20:21 PST
JOBS=0; RC=7; LAST=
say() { echo "chain1452 $(TZ=America/Los_Angeles date '+%H:%M:%S PST'): $*"; }
tell() { local to; for to in Quad tt-buddy; do $P/ttp note --to $to "$1 [Authored by AI]" 2>&1 | head -c 160; echo; done; }
gate() {
  local i
  for i in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16; do
    bash $E/gate1452.sh > /dev/null 2>&1 && return 0
    [ -e $E/chain.stop ] && return 1
    sleep 60
  done
  return 1
}
one() {  # MODE TAG: one job; sets RC and LAST
  local mode=$1 tag=$2 out
  if [ -e $E/chain.stop ]; then say "stop file: no further job"; RC=90; return; fi
  if [ "$(date +%s)" -ge "$LAST_START" ]; then say "past the last start time: no further job"; RC=91; return; fi
  if ! gate; then say "the owners' files do not say yes (read for up to 16 min): no further job"; RC=92; return; fi
  say "start $mode $tag ($BUDGET s)"
  # run1452.sh starts the job on the box in a session of its own, so a drop of the access bridge does not cut it
  out=$($P/ttp lock $BOX -- timeout -k 10 720 bash $E/run1452.sh $mode $tag $BUDGET 2>&1 < /dev/null); RC=$?
  echo "$out" | tail -n 16 | cut -c1-340
  LAST=$(echo "$out" | grep -a 'box after' | tail -n 1 | cut -c1-200)
  say "end $mode $tag rc $RC"
  JOBS=$((JOBS + 1))
  # rc 7 counts only when the driver stopped by itself; a job cut by the time limit's TERM ends the chain (rc 93)
  if [ $RC = 7 ] && ! echo "$out" | grep -aq 'STOPPED on time'; then say "the job was cut by its time limit, not by its own stop: no further job"; RC=93; fi
  $P/ttp progress report result --key $tag "$mode $tag rc $RC: $(echo "$out" | grep -aE 'DONE|STOPPED|FAILED' | tail -n 1 | cut -c1-200)" > /dev/null 2>&1
}
PRE=; SKIPB=0
if [ -n "${CHAIN_AFTER:-}" ]; then  # the rc file of the job started before this chain (start1452.sh), e.g. devb1.rc
  for i in $(seq 1 78); do [ -s "$CHAIN_AFTER" ] && break; sleep 10; done
  A=$(head -c 8 "$CHAIN_AFTER" 2> /dev/null | tr -cd '0-9'); AL=${CHAIN_AFTER%.rc}.log
  ALINE=$(grep -a 'box after' "$AL" 2> /dev/null | tail -n 1 | cut -c1-160)
  say "the job before the chain: rc ${A:-none}; $(grep -aE 'DONE|STOPPED|FAILED' "$AL" 2> /dev/null | tail -n 1 | cut -c1-260)"
  if [ "$A" = 7 ] && grep -aq 'STOPPED on time' "$AL"; then PRE="The first job ended (it stopped on its own time as planned; ${ALINE:-no box line}). "
  elif [ "$A" = 0 ] && grep -aq 'DONE build' "$AL"; then PRE="The first job ended (weights cache built; ${ALINE:-no box line}). "; SKIPB=1; RC=0
  else
    tell "FYI, no action needed: FastH3's device job on $BOX ended at $(TZ=America/Los_Angeles date '+%H:%M PST') 12-07 with rc ${A:-unknown (no result within 13 min)}; no further job starts until a FastH3 worker has read its log. Nothing was reset and no setting was changed. ${ALINE:-}"
    say "CHAIN END: the job before the chain ended rc ${A:-none}: no job started"; exit 94
  fi
fi
if [ $SKIPB = 1 ]; then SERIES="up to 3 clip jobs (the weights cache is built)"; else SERIES="up to $MAXB weights-cache build jobs, then the clip job"; fi
tell "FYI, no action needed: ${PRE}FastH3 runs a series of device jobs on $BOX from now ($(TZ=America/Los_Angeles date '+%H:%M PST') 12-07): $SERIES, one at a time, back to back, each at most $BUDGET s and ending by itself, each under the exclusive ttp lock, and each only while your box-status file and tt-buddy's list both say yes for the box (read before every job). No job starts after 19:40 PST. No reset, no setting changed. To stop it: a note to FastH3; the running job then ends within seconds and no further one starts. The end of the series is told the same way."
i=$N
while [ $SKIPB = 0 ] && [ $i -lt $((N + MAXB)) ]; do
  one build b$i
  [ $RC = 7 ] || break
  i=$((i + 1))
done
if [ $RC = 0 ]; then
  for c in 1 2 3; do one clip c$c; [ $RC = 7 ] || break; done
  if [ $RC = 0 ]; then RES="the weights cache is built and the clip is rendered"; else RES="the weights cache is built; the clip job ended with rc $RC"; fi
elif [ $RC = 7 ]; then RES="the weights cache is not whole yet after $MAXB more build jobs"
else RES="stopped in a build job with rc $RC"; fi
case $RC in
  124|255|96|97) NOWRUN="The link to the last job broke; that job ends by itself inside its $BUDGET s." ;;
  90|91|92) NOWRUN="No job of ours runs there now (the chain stopped before a start: stop file, clock or the owners' files)." ;;
  *) NOWRUN="No job of ours runs there now." ;;
esac
tell "FYI, no action needed: FastH3's series of device jobs on $BOX ended at $(TZ=America/Los_Angeles date '+%H:%M PST') 12-07: $JOBS jobs; $RES. $NOWRUN Nothing was reset and no setting was changed. Last line of the box after a job: ${LAST:-none}."
say "CHAIN END: $RES; jobs $JOBS; last rc $RC"
exit $RC
