#!/bin/bash
# Task 1769, detached driver (10:25 PST 12-13, device order of message id 5355): the one luma-stage job enters
# yyz2-d30u08's line only when the loudness proof (task 1775, continues task 1773) is done there. Waits, one read-only
# check a minute, until task 1775 has filed its `ROWS card level 3` note or has ended, and the box's lock is free with
# an empty queue (probe1769.sh); then the one send and the measure (go1769.sh _run). Never stops another job.
# Exit: go1769.sh _run's (0 all rows, 7, 6, 4, 3, 5, 75 box busy at the send), 2 already sent, 75 stop file or 4 h over.
set -u
P=/home/smarton/fasth3/tt-metal/tt-project; D=/home/smarton/fasth3/data/luma-stages; TTP=$P/harness/bin/ttp
now() { TZ=America/Los_Angeles date '+%H:%M PST'; }
mkdir -p $D/chain
[ -s $D/chain/SENT ] && { echo "already sent: $(cat $D/chain/SENT)"; exit 2; }
proof_done() {
    grep -qsE '^[0-9:]+ PST ROWS card level 3:' $P/state/runs/7[0-9][0-9][0-9]/progress.md && return 0
    timeout 40 $TTP task FastH3 show 1775 2> /dev/null | sed -n '2p' | grep -qE 'status: (done|failed|cancelled|blocked|needs_review)'
}
for i in $(seq 1 240); do
    [ -e $D/chain/STOP ] && { echo "wait1769: stop file, nothing sent $(now)"; exit 75; }
    if proof_done && $P/t1769/probe1769.sh > /dev/null 2>&1; then
        tag=t1769-em-a1769-1-$(date +%H%M%S)
        echo "$tag sent $(now)" > $D/chain/SENT
        $TTP note "RATE: luma stages $(now)" 2>&1 | head -n 2
        echo "wait1769: sending $tag $(now)"
        $P/t1769/go1769.sh _run $tag; rc=$?
        [ $rc = 75 ] && rm -f $D/chain/SENT
        $TTP progress report result --key wait1769 "luma-stage job $tag ended rc=$rc" > /dev/null 2>&1
        exit $rc
    fi
    sleep 60
done
$TTP progress report failure --key wait1769 "4 h over: task 1775 not done on yyz2-d30u08 or the box never free; nothing sent" > /dev/null 2>&1
echo "wait1769: 4 h over, nothing sent $(now)"; exit 75
