#!/bin/bash
# task 1469: the wait probe of the shift 12 reference render's chain (local files only, about a second; its one write
# is probe-route.up in the data folder, the time it first saw the ssh route up).
#   probe1469.sh clip|all [CAP_EPOCH] [RATE_BY_EPOCH]
# Exit 0 once a reader is needed (clip measured, chain ended, render gone or stalled, watcher silent, cap); 1 while not.
D=/home/smarton/fasth3/data/t1469
# the chain's job name: chain.name when a run had to start it a second time (ttp detach takes a name once a run)
CH=$(head -c 40 $D/chain.name 2> /dev/null | tr -dc a-z0-9); CH=${CH:-go1469d}
TTP=/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp
RUN=$(head -c 300 $D/chain.run 2> /dev/null | head -n 1)
A=$(sed -n 's/^box=//p' $D/go.state 2> /dev/null | tail -n 1); L=$D/watch-$A.last
MODE=${1:-clip}; CAP=${2:-0}; RATEBY=${3:-0}; now=$(date +%s)
pass() { echo "task 1469 wait is over: $*"; exit 0; }
[ "$MODE" = clip ] && [ -e $D/CLIP-POSTED ] && pass "the shift 12 reference clip is fetched and measured (CLIP-POSTED)"
[ -n "$RUN" ] || pass "no chain run folder is recorded in $D/chain.run (the chain was never started)"
[ -s "$RUN/$CH.rc" ] && pass "chain $CH ended with rc $(head -c 20 "$RUN/$CH.rc" | tr -d '\n')"
timeout 30 "$TTP" detach --check "$RUN/$CH.rc" > /dev/null 2>&1; c=$?
{ [ $c = 0 ] || [ $c = 4 ]; } && pass "chain $CH ended or is gone (detach check $c)"
if [ -n "$A" ] && [ -f "$L" ]; then
  age=$((now - $(stat -c %Y "$L")))
  f() { grep -m1 '^sig:' "$L" | tr ' ' '\n' | grep -m1 "^$1=" | cut -d= -f2; }
  fwd=$(f fwd); rdone=$(f rdone); dn=$(f done)
  alive=$(grep -m1 '^alive:' "$L" | cut -d' ' -f2)
  bu=$(grep -m1 '^blk:' "$L" | grep -o '"unix": [0-9]*' | grep -o '[0-9]*$')
  [ "$alive" = 0 ] && [ "${dn:-0}" = 0 ] && [ ! -e $D/STOPPED ] && ! grep -q '^leave:' "$L" \
    && pass "the render's process is gone on $A before DONE (${fwd:-?} of 4 forwards saved, clip decoded: ${rdone:-?})"
  [ "${fwd:-0}" -lt 4 ] && [ -n "$bu" ] && [ $age -lt 900 ] && [ $((now - bu)) -gt 2700 ] \
    && pass "no transformer block logged on $A for $(((now - bu) / 60)) min with ${fwd:-0} of 4 forwards saved"
  if { [ "$MODE" = clip ] && [ "${rdone:-0}" = 0 ]; } || { [ "$MODE" = all ] && [ "${dn:-0}" = 0 ]; }; then
    # a silent watcher wakes a reader only while the ssh route to the box is up (seen up by this probe for 15 min):
    # with the route down the watcher retries every 4 min by itself and a reader could do nothing
    rp=$(ssh -G "$A" 2> /dev/null | awk '$1 == "port" {print $2; exit}')
    if [ -n "$rp" ] && ss -ltn 2> /dev/null | grep -q "127\.0\.0\.1:$rp "; then
      [ -s $D/probe-route.up ] || echo $now > $D/probe-route.up
      up=$((now - $(head -c 12 $D/probe-route.up | tr -dc 0-9)))
      [ $age -gt 1500 ] && [ $up -gt 900 ] && pass "the watcher has not read $A for $((age / 60)) min with the ssh route up for $((up / 60)) min (watcher)"
    else
      rm -f $D/probe-route.up
    fi
  fi
  [ "$RATEBY" -gt 0 ] && [ $now -ge "$RATEBY" ] && ! grep -q '^rate=1' "$D/watch-$A.state" 2> /dev/null \
    && pass "no RATE from the watcher by $(TZ=America/Los_Angeles date -d @$RATEBY +'%H:%M PST')"
fi
[ "$CAP" -gt 0 ] && [ $now -ge "$CAP" ] && pass "the time cap $(TZ=America/Los_Angeles date -d @$CAP +'%H:%M PST') passed"
echo "waits on the reference render of task 1469 at video shift 12 (chain $CH), phase $MODE"
exit 1
