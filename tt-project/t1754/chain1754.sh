#!/bin/bash
# t1754: the device case, then the served-order job with the reuse on and off, one after the other on
# yyz2-d30u08 (each under the box lock inside tip1754.sh go). Usage: chain1754.sh <commit 12 hex> <tag suffix>
# Exit: the first non-zero code of the two (75: the box was busy, nothing ran for that part).
C=$1; S=$2
ME=$(readlink -f "$0"); H=$(dirname "$ME")
[ -n "$C" ] && [ -n "$S" ] || { echo "usage: chain1754.sh <commit 12 hex> <tag suffix>"; exit 2; }
bash $H/tip1754.sh go case$S 150 $C case; rc=$?
echo "chain1754: case rc $rc"
[ $rc = 0 ] || exit $rc
bash $H/tip1754.sh go run$S 570 $C run; rc=$?
echo "chain1754: run rc $rc"
exit $rc
