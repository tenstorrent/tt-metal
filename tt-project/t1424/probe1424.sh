#!/bin/bash
# t1424 wait probe: read-only, run from /home/smarton/fasth3/tt-metal, under a minute. Exit 0 when the blx04 chain of the
# 11-15 tree (c1424T1115) ended, or when the exabox pre-check batch (exa.job) ended "fit" (trees staged: renders may go to
# that node); else one constant line and exit 1.
D=tt-project/t1424
if [ -e $D/c1424T1115.done ]; then echo "blx04 chain c1424T1115 ended rc $(head -c 8 $D/c1424T1115.done)"; exit 0; fi
j=$(head -c 12 $D/exa.job 2>/dev/null | tr -cd 0-9)
if [ -n "$j" ]; then
  e=$(timeout 40 tt-project/harness/bin/fasth3-exabox-conn ssh "head -c 200 /data/smarton/fasth3/t1424/end.$j" 2>/dev/null | head -c 200)
  case "$e" in fit*) echo "exabox batch $j ended: $e"; exit 0;; esac
fi
echo "waiting: blx04 chain c1424T1115 (the 11-15 tree) or the exabox pre-check batch"; exit 1
