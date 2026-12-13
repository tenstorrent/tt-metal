#!/bin/bash
# Task 1769: the one send with its read-only checks first, then the stage measure. Run inside a worker run
# (ttp detach writes into that run's folder).
#   go1769.sh            exit 0 sent (prints the tag and ttp detach's retry_when), 75 box held or queued (nothing
#                        sent), 2 already sent
#   go1769.sh _run TAG   what the detached job runs: the send, then the measure of the pulled stage frames
set -u
P=/home/smarton/fasth3/tt-metal/tt-project; D=/home/smarton/fasth3/data/luma-stages; BOX=yyz2-d30u08
TTP=$P/harness/bin/ttp
now() { TZ=America/Los_Angeles date '+%H:%M PST'; }
if [ "${1:-}" = _run ]; then
    $P/t1769/send1769.sh send "$2"; rc=$?
    if ls $D/out/em-a1769/frames/*.f4.npy > /dev/null 2>&1; then $P/t1769/measure1769.sh stages; echo "go1769 measure rc=$?"; fi
    echo "GO_END rc=$rc $(now)"; exit $rc
fi
mkdir -p $D/chain
[ -s $D/chain/SENT ] && { echo "already sent: $(cat $D/chain/SENT)"; exit 2; }
$P/t1769/probe1769.sh || exit 75
tag=t1769-em-a1769-1-$(date +%H%M%S)
$TTP detach send1769 --idle-ok "waits on the yyz2-d30u08 lock" -- $P/t1769/go1769.sh _run $tag || { echo "detach failed"; exit 1; }
echo "$tag sent $(now)" > $D/chain/SENT
$TTP note "RATE: luma stages $(now)" | head -2
echo "sent $tag; log $D/chain/$tag.log"
