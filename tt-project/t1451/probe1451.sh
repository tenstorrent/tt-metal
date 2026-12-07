#!/bin/bash
# probe1451.sh: the wait probe of task 1451 (model-free, read-only on exabox, under a minute).
# Exit 0 once the smoke run (tmp/stage.run) has ended, or once the pre-check run of its node (tmp/chk.run) has
# ended without a pass (then the smoke run can never be queued and is to be cancelled); 1 while neither;
# 255 while the shared connection to exabox is down. Each run is read with one `submit.sh status` call; a pre-check
# that passed is remembered in /home/smarton/fasth3/data/t1451/probe/precheck.pass and not read again.
R=/home/smarton/fasth3/tt-metal; X=$R/tt-project/exabox/submit.sh; T=$R/tt-project/t1451/tmp
P=/home/smarton/fasth3/data/t1451/probe
S=$(cat $T/stage.run 2>/dev/null); C=$(cat $T/chk.run 2>/dev/null)
[ -n "$S" ] && [ -n "$C" ] || { echo "probe1451: no run name in $T"; exit 2; }
out=$(timeout 25 $X status "$S" 2>&1); rc=$?
echo "$out" | tail -c 1500 > $P/stage.status
case $rc in
  0) echo "probe1451: smoke run $S ended: $(grep -a -m1 -oE 'RUN_RC=[^ ]+|DRIVER_GONE|NO_RUN' <<<"$out")"; exit 0;;
  1) ;;
  *) echo "probe1451: waiting on exabox run $S (no answer from exabox)"; exit 255;;
esac
if [ ! -e $P/precheck.pass ]; then
  out=$(timeout 25 $X status "$C" 2>&1); rc=$?
  echo "$out" | tail -c 1500 > $P/chk.status
  if [ $rc = 0 ]; then
    if grep -aq 'RUN_RC=0 ' <<<"$out"; then date > $P/precheck.pass
    else echo "probe1451: pre-check run $C ended without a pass: $(grep -a -m1 -oE 'RUN_RC=[^ ]+|DRIVER_GONE|NO_RUN' <<<"$out")"; exit 0; fi
  fi
fi
echo "probe1451: waiting on exabox run $S"; exit 1
