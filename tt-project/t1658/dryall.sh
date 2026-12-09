#!/bin/bash
# t1658: the full dry cases (A B C D E G F) of the ported candidate bodies in <dir>, one after the other
# (fasth3-cpu: one process at a time, nice 19), then lane body 1593 again as the check of the changed dry1649.sh.
# Run: bash tt-project/t1658/dryall.sh [dir with job<n>.sh, default /tmp/t1658/out]
P=/home/smarton/fasth3/tt-metal/tt-project; O=${1:-/tmp/t1658/out}; rc=0
for n in 1597 1591 1612 1637; do DRY_BODY=$O/job$n.sh $P/harness/bin/fasth3-cpu bash $P/t1649/dry1649.sh $n || rc=1; done
$P/harness/bin/fasth3-cpu bash $P/t1649/dry1649.sh 1593 || rc=1
echo "DRYALL rc $rc"; exit $rc
