#!/bin/bash
# jitcopy1492.sh: task 1492's own copy of the kernel cache task 1474's jobs filled (data/t1474/jit), so this task's
# jobs write new kernels only under data/t1492. CPU only; run through fasth3-cpu. /home is btrfs: a reflink copy.
set -eo pipefail
Q=/home/smarton/fasth3/data/t1492; R=/home/smarton/fasth3/data/t1474
[ -e $Q/jit.copied ] && { echo "already copied: $(cat $Q/jit.copied)"; exit 0; }
[ -d $R/jit ] || { echo "no $R/jit"; exit 3; }
[ ! -e $Q/jit.new ] || { echo "$Q/jit.new is in the way (an earlier copy stopped): look at it first"; exit 4; }
cp -a --reflink=auto $R/jit $Q/jit.new; mv $Q/jit.new $Q/jit
echo "from data/t1474/jit $(TZ=America/Los_Angeles date '+%F %H:%M PST')" > $Q/jit.copied; cat $Q/jit.copied
