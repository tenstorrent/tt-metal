#!/bin/bash
# probe1464.sh first|second: the two waits of task 1464. Model-free, read-only, a second or two.
#   first:  passes once the detached scoring job score1445c of run 5345 (task 1445's list-port.txt) has ended.
#   second: passes once this task's score1464b (list-port2.txt) has ended too, or 25 minutes after score1445c
#           ended (then finish1464.sh finds rows missing and the task wakes to judge).
# Exit 0 = the wait is over, whatever the outcome; every other result is exit 1. It prints the same line each time.
T=/home/smarton/fasth3/tt-metal/tt-project
A=$T/state/runs/5345/score1445c.rc
B=$T/state/runs/5370/score1464b.rc
ended() {  # ttp detach --check: 0 ended rc 0, 4 ended or gone without success, 1 running, 2 never recorded
    "$T/harness/bin/ttp" detach --check "$1" >/dev/null 2>&1
    case $? in 0|4) return 0 ;; *) return 1 ;; esac
}
case "${1-}" in
first)
    echo "task 1464 waits on the detached scoring job score1445c (tt-project/state/runs/5345/score1445c.rc)"
    ended "$A" && exit 0
    exit 1 ;;
second)
    echo "task 1464 waits on the detached scoring job score1464b (tt-project/state/runs/5370/score1464b.rc), at most 25 min after tt-project/state/runs/5345/score1445c.rc"
    ended "$A" || exit 1
    ended "$B" && exit 0
    [ -e "$A" ] || exit 0  # score1445c is gone without an exit code: no clock to wait by
    [ $(( $(date +%s) - $(stat -c %Y "$A") )) -ge 1500 ] && exit 0
    exit 1 ;;
*)
    echo "usage: probe1464.sh first|second"
    exit 1 ;;
esac
