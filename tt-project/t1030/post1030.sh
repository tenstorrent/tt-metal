#!/bin/bash
# t1030: waits for label shift's clips (the chain's line in chain1030.labels), then the mechanical part of the shift
# table (post_shift.py numbers: copies, shimmer numbers, stills), CPU only through fasth3-cpu.
#   ttp detach post1030 --idle-ok "waits on the blx04 broker job of label shift" -- bash tt-project/t1030/post1030.sh
D=$(cd "$(dirname "$0")" && pwd); P=/home/smarton/fasth3/tt-metal/tt-project
n=0; until grep -q '^shift ' $D/chain1030.labels 2> /dev/null || [ -e $D/chain1030.done ]; do
  n=$((n + 1)); [ $n -le 1440 ] || { echo "label shift not ended after 12 h"; exit 3; }; sleep 30; done
cat $D/chain1030.labels 2> /dev/null
$P/harness/bin/fasth3-cpu /home/smarton/fasth3/tt-metal/python_env/bin/python $D/post_shift.py numbers
