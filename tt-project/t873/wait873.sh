#!/bin/bash
# retry_when of t873 (read-only): 0 once the exabox profile run ended, or once the blx04 A/B chain ended and it is
# past 17:45 PST 11-27 (then the blx04 answer does not wait for exabox); 1 while neither.
R=/home/smarton/fasth3/tt-metal; RUN=t873-swap-1128T002217
timeout 50 $R/tt-project/exabox/submit.sh status $RUN > /dev/null 2>&1; ex=$?
[ $ex != 0 ] || { echo "exabox run $RUN ended"; exit 0; }
$R/tt-project/harness/bin/ttp detach --check $R/tt-project/state/runs/3230/chain873.rc > /dev/null 2>&1; c=$?
if { [ $c = 0 ] || [ $c = 4 ]; } && [ "$(date +%s)" -ge 1795830300 ]; then
  echo "blx04 chain873 ended (detach check $c); exabox run $RUN not yet (status rc $ex)"; exit 0; fi
echo "waiting on exabox job 242186 on bh-glx-120-a06u08 (status rc $ex) and blx04 broker job 897 (chain873, detach check $c)"; exit 1
