#!/bin/bash
# retry_when of task 1457's wait (read-only, model-free). Exit 0 once there is something to read and act on:
#   the parked checks of run 5489 (head ddc859a8060c) have ended, with any outcome, and
#   chain c1484a of task 1484 (blx04 job 992: the Flash device test alone, on the same head) is done, and,
#   only when both read as a push (checks rc 0, device verdict passed or "not ended"), GitHub ssh works.
# Exit 1, with one unchanging line, while any of these is open.
P=/home/smarton/fasth3/tt-metal; D=$P/tt-project/t1463; R0=$P/tt-project/state/runs/5489
WAIT="task 1457: waiting on the parked checks of run 5489, blx04 chain c1484a (job 992) and, for the push, GitHub ssh"
$P/tt-project/harness/bin/ttp checks --result $R0 >/dev/null 2>&1
[ $? = 1 ] && { echo "$WAIT"; exit 1; }
[ -e $D/c1484a.done ] || { echo "$WAIT"; exit 1; }
rc=$(cat $R0/checks.rc 2>/dev/null)
v=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["verdict"])' \
  /home/smarton/fasth3/data/t1463/out/e2e4e/e2e.json 2>/dev/null)
# job 992 preempted or killed (no verdict) and task 1484's second chain is in flight: its end is the one to read
[ -z "$v" ] && [ -e $D/c1484b.state ] && [ ! -e $D/c1484b.done ] && { echo "$WAIT"; exit 1; }
if [ "$rc" = 0 ]; then
  case "$v" in passed | "not ended"*) bash $P/tt-project/t1457/gh-ssh.sh >/dev/null 2>&1 || { echo "$WAIT"; exit 1; } ;; esac
fi
echo "task 1457: checks rc '${rc:-none}', device test verdict '${v:-none}': ready to read"
exit 0
