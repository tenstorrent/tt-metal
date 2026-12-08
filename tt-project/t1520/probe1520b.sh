#!/bin/bash
# probe1520b.sh: the wait of task 1520 after run 5806. Exit 0 once the rows of job j4 (1344x768 at 4, 6 and 8 s) are
# made or their driver died, the device chain ended without its done file, or the 5 s landing helper ended with an
# error; 1 while they are at work.
R5=/home/smarton/fasth3/tt-metal/tt-project/state/runs/5685
R8=/home/smarton/fasth3/tt-metal/tt-project/state/runs/5806
T=$(cd "$(dirname "$0")" && pwd); B=/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp
if [ -e "$T/rows1520.j4.done" ]; then echo "t1520: rows of j4 made"; exit 0; fi
if "$B" detach --check $R8/rows1520c.rc > /dev/null 2>&1; then echo "t1520: rows driver ended"; exit 0; fi
if "$B" detach --check $R5/chain1520b.rc > /dev/null 2>&1 && [ ! -e "$T/chain1520.done" ]; then
  echo "t1520: device chain ended without its done file"; exit 0
fi
if [ -s $R8/land5s.rc ] && [ "$(tr -d '[:space:]' < $R8/land5s.rc)" != 0 ]; then
  echo "t1520: the 5 s landing helper ended with an error"; exit 0
fi
echo "t1520: waits on blx04 job j4 (1344x768 at 4, 6 and 8 s) and its rows"; exit 1
