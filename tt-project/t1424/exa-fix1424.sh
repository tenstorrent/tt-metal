#!/bin/bash
# t1424 (blx04, detached, after exa-stage1424.sh): if the pre-check batch ran before the tree copy was complete (its
# end.<job> says "failed"), queue it once more with exa-sub1424.sh and record the new job id in exa.job. One ssh call.
set -u; R=/home/smarton/fasth3/tt-metal; D=$R/tt-project/t1424; C=$R/tt-project/harness/bin/fasth3-exabox-conn
RC=$1   # the copy job's rc file
for i in $(seq 1 120); do [ -e "$RC" ] && break; sleep 30; done
[ -e "$RC" ] && [ -e $D/exa.copied ] || { echo "copy not verified: nothing done"; exit 1; }
j=$(head -c 12 $D/exa.job | tr -cd 0-9)
out=$(timeout 120 $C ssh "T=/data/smarton/fasth3/t1424; if head -c 6 \$T/end.$j 2>/dev/null | grep -q '^failed' && [ -f \$T/exa-sub1424.sh ]; then bash \$T/exa-sub1424.sh; else echo KEEP $j; fi" 2>&1 | tail -c 300)
echo "$out"
n=$(echo "$out" | sed -n 's/^SUBMITTED \([0-9]*\).*/\1/p' | head -1)
[ -n "$n" ] && { echo "$n" > $D/exa.job.tmp && mv $D/exa.job.tmp $D/exa.job; echo "resubmitted as $n at $(date -u +%FT%TZ)"; }
exit 0
