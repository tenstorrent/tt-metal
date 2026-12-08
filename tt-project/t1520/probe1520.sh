#!/bin/bash
# probe1520.sh: the wait of task 1520. Exit 0 once the rows driver ended (rows made or it died), or the device chain
# ended without its done file (the rows driver would then wait for ever); 1 while both are at work.
R=/home/smarton/fasth3/tt-metal/tt-project/state/runs/5685
T=$(cd "$(dirname "$0")" && pwd); B=/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp
if "$B" detach --check $R/rows1520b.rc > /dev/null 2>&1; then echo "t1520: rows driver ended"; exit 0; fi
if "$B" detach --check $R/chain1520b.rc > /dev/null 2>&1 && [ ! -e "$T/chain1520.done" ]; then
  echo "t1520: device chain ended without its done file"; exit 0
fi
echo "t1520: waits on its blx04 device chain and the rows driver"; exit 1
