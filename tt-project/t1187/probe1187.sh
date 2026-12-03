#!/bin/bash
# probe1187.sh: the retry_when of task #1187's wait (read-only, seconds). 0 once the measure step (after1187.sh
# measure) has ended, whatever its outcome, or a render chain is gone without its .done file; 1 while they run.
T=/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp
R=${T1187_RUN:-/home/smarton/fasth3/tt-metal/tt-project/state/runs/4344}; D=/home/smarton/fasth3/tt-metal/tt-project/t1187
STEP=${1:-after1187m}; shift
$T detach --check $R/$STEP.rc > /dev/null 2>&1; m=$?
if [ $m != 1 ]; then echo "t1187: the step $STEP ended (check rc $m)"; exit 0; fi
for n in "${@:-c1187b c1187d c1187a}"; do for c in $n; do
  $T detach --check $R/$c.rc > /dev/null 2>&1; k=$?
  if [ $k != 1 ] && [ ! -e $D/$c.done ]; then echo "t1187: chain $c is gone without its done file (check rc $k)"; exit 0; fi
done; done
echo "t1187: waiting on the blx04 chains and the step $STEP ($(ls $D/c1187*.done 2>/dev/null | wc -l) chain(s) ended)"; exit 1
