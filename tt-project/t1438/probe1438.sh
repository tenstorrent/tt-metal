#!/bin/bash
# task 1438: the wait probe of the reference render's chain (read-only, local files only, about a second).
#   probe1438.sh clip|all [CAP_EPOCH] [RATE_BY_EPOCH]
# Exit 0: the wait is over, the reason is printed (the clip is posted, the chain ended or failed, the render's process
# is gone, no block or no read of the box for too long, a time cap). Exit 1: not yet (one fixed line).
D=/home/smarton/fasth3/data/t1438; RUN=/home/smarton/fasth3/tt-metal/tt-project/state/runs/5343; CH=watch1438e
TTP=/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp; A=yyz2-c28u08; L=$D/watch-$A.last
MODE=${1:-clip}; CAP=${2:-0}; RATEBY=${3:-0}; now=$(date +%s)
pass() { echo "task 1438 wait is over: $*"; exit 0; }
[ "$MODE" = clip ] && [ -e $D/CLIP-POSTED ] && pass "the reference clip is fetched and measured (CLIP-POSTED)"
[ -e $D/DRY-FAILED ] && [ ! -e $D/DRY-FAILED.seen ] && pass "the small dry run on blx04 failed (DRY-FAILED)"
[ -s $RUN/$CH.rc ] && pass "chain $CH ended with rc $(head -c 20 $RUN/$CH.rc | tr -d '\n')"
timeout 30 "$TTP" detach --check $RUN/$CH.rc > /dev/null 2>&1; c=$?
{ [ $c = 0 ] || [ $c = 4 ]; } && pass "chain $CH ended or is gone (detach check $c)"
if [ -f $L ]; then
  age=$((now - $(stat -c %Y $L)))
  f() { grep -m1 '^sig:' $L | tr ' ' '\n' | grep -m1 "^$1=" | cut -d= -f2; }
  fwd=$(f fwd); rdone=$(f rdone); dn=$(f done)
  alive=$(grep -m1 '^alive:' $L | cut -d' ' -f2)
  bu=$(grep -m1 '^blk:' $L | grep -o '"unix": [0-9]*' | grep -o '[0-9]*$')
  [ "$alive" = 0 ] && [ "${dn:-0}" = 0 ] \
    && pass "the render's process is gone on $A before DONE (${fwd:-?} of 4 forwards saved, clip decoded: ${rdone:-?})"
  # a block of the transformer is logged every 6 min while a forward runs (10-12 min across two forwards)
  [ "${fwd:-0}" -lt 4 ] && [ -n "$bu" ] && [ $age -lt 900 ] && [ $((now - bu)) -gt 2700 ] \
    && pass "no transformer block logged on $A for $(((now - bu) / 60)) min with ${fwd:-0} of 4 forwards saved"
  # the watcher reads the box every 4 min, except while it fetches and measures the finished clip
  if { [ "$MODE" = clip ] && [ "${rdone:-0}" = 0 ]; } || { [ "$MODE" = all ] && [ "${dn:-0}" = 0 ]; }; then
    [ $age -gt 3600 ] && pass "the watcher has not read $A for $((age / 60)) min (ssh route or watcher)"
  fi
fi
[ "$RATEBY" -gt 0 ] && [ $now -ge "$RATEBY" ] && ! grep -q '^rate=1' $D/watch-$A.state 2> /dev/null \
  && pass "no RATE from the watcher by $(TZ=America/Los_Angeles date -d @$RATEBY +'%H:%M PST')"
[ "$CAP" -gt 0 ] && [ $now -ge "$CAP" ] && pass "the time cap $(TZ=America/Los_Angeles date -d @$CAP +'%H:%M PST') passed"
echo "waits on the reference render of task 1438 (chain $CH, render on $A), phase $MODE"
exit 1
