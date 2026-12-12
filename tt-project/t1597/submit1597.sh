#!/bin/bash
# t1597, blx04 side: send one FastH3 device job to f201's broker. The caller holds the box lock:
#   ttp occupancy f201 --step test && ttp lock --timeout 1500 f201 -- tt-project/t1597/submit1597.sh <tag> <budget 150..570 s> <label> <plan> [file under tasks/]
# It asks the gate first (gate1597.sh check: Quad's hold, the broker's queue, sulphur's idle check) and sends nothing on a
# BUSY (exit 75). The job is preemptable and the broker ends it at 600 s. It prints the broker's answer (the job id) and
# does not wait for the job: read $T/jobs/<tag>/result on the box (DONE, STOPPED, REFUSED <why>, FAILED).
set -u
P=/home/smarton/fasth3/tt-metal/tt-project; BOX=f201; T=/home/smarton/fasth3-f201
[ $# -ge 4 ] || { echo "usage: submit1597.sh <tag> <budget 150..570 s> <label> <plan> [file under tasks/]"; exit 2; }
TAG=$1; BUDGET=$2; LABEL=$3; PLAN=$4; MORE=${5:-}
case $TAG in ''|*[!A-Za-z0-9_-]*) echo "job tag: letters, digits, _ and - only"; exit 2 ;; esac
case $BUDGET in ''|*[!0-9]*) echo "budget in seconds"; exit 2 ;; esac
[ "$BUDGET" -ge 150 ] && [ "$BUDGET" -le 570 ] || { echo "budget 150..570 s, never more"; exit 2; }
case $LABEL in ''|*[!a-z0-9-]*) echo "label: a-z, 0-9 and -"; exit 2 ;; esac
case $PLAN in ''|*[!a-z0-9,-]*) echo "plan: tokens of a-z, 0-9 and -, joined by commas"; exit 2 ;; esac
case $MORE in *..*|/*|*[!A-Za-z0-9_./-]*) echo "more: a file under $T/tasks"; exit 2 ;; esac
g=$($P/t1597/gate1597.sh check); rc=$?; echo "GATE $g"
[ $rc = 0 ] || exit 75
# The serving project's read-only warm-cover check, right before the submit (message id 5011): no pass, no submit.
w=$($P/harness/bin/fasth3-warm-cover $BOX); rc=$?; echo "COVER $w"
[ $rc = 0 ] || exit 75
exec ssh -o BatchMode=yes -o ConnectTimeout=15 $BOX "tt-device-mcp run-bg -w $T -t 600 --preemptable '$T/bin/job1597.sh flash $TAG $BUDGET $LABEL $PLAN $MORE'"
