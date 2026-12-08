#!/bin/bash
# jitcopy1474.sh: task 1474's own copy of the kernel cache task 1444's jobs filled (data/t1444/jit, itself a copy of
# data/t1429/jit), so this task's jobs write new kernels only under data/t1474. CPU only; run through fasth3-cpu.
set -eo pipefail
Q=/home/smarton/fasth3/data/t1474; R=/home/smarton/fasth3/data/t1444
[ -e $Q/jit.copied ] && { echo "already copied: $(cat $Q/jit.copied)"; exit 0; }
rm -rf $Q/jit.new; cp -a $R/jit $Q/jit.new; mv $Q/jit.new $Q/jit
echo "from data/t1444/jit $(date -u +%FT%TZ)" > $Q/jit.copied; cat $Q/jit.copied
