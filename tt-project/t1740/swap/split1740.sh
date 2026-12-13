#!/bin/bash
# split1740.sh <tag> <budget s> <label> <clip,clip,...> <env file>: one process per clip of the plan, all inside one job's budget.
# Why: a second clip length in one process stops at "audio CCL is not prepared for this decoder/shape; warm before capture" (job lenc-1, 08:10 PST 12-13).
T=$(dirname "$0"); TAG=$1; e=$(( $(date +%s) + $2 )); r=0; i=0
for p in ${4//,/ }; do
  i=$((i + 1)); left=$((e - $(date +%s)))
  [ $left -gt 110 ] || { echo "split1740: no time left for $p ($left s)"; r=7; break; }
  bash $T/job1740.sh flash ${TAG}p$i $left $3 $p $5 lightx2v || r=$?
done
exit $r
