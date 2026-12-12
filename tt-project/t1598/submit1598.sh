#!/bin/bash
# t1598, blx04 side: the only way a FastH3 device job is sent to f202 (om-f2-gbh02, a TYO2 serving box of sulphur's).
# Users come first on that box: a job is sent only while it is not actively serving, always preemptable, 600 s at most
# (never 1200), one FastH3 job at a time. Anything else: one BUSY line and exit 75, nothing submitted.
# Usage: submit1598.sh check                                   read only: would a job be sent now (GO, or BUSY and why)
#        submit1598.sh status                                  read only: our last job, who runs or waits, the idle signal
#        submit1598.sh submit <tag> <budget s, 150..570> [<label> [<plan> [<file under tasks/>]]]
# The checks, in this order, each one a refusal (before them: a hold of the serving project's on file, HOLD):
#   1. the charter carries the exception of message id 4386 (a device job on a serving box "as long as it's not
#      actively serving"); the worker that calls this also sees it in its own Restrictions block
#   2. `ttp occupancy f202 --step test --fresh` says no live stream holds the box
#   3. on the box, gate1598.sh: sulphur's route for us is on file (ROUTE), no FastH3 job of ours runs or waits,
#      sulphur's own idle signal (ltx-idle-check: no stream hold, no user job running or pending) exits 0, and the
#      broker shows nothing queued and nothing running but the serving worker past its own time limit
# The job body (job1598.sh) re-reads the idle signal every 5 s and leaves the device by itself when a user arrives.
set -uo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; TTP=$P/harness/bin/ttp
. $P/t1598/lane1598.env
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"
MODE=${1:?check, status or submit}
[ -n "$T" ] || { echo "BUSY the lane folder is not set yet (T= in lane1598.env, from sulphur's answer): nothing is submitted"; exit 75; }
# A hold the serving project asked for (HOLD beside this script: line 1 an epoch, line 2 who asked and why): nothing
# is sent and `check` reads BUSY before that time. `status` stays readable.
H=$P/t1598/HOLD
if [ "$MODE" != status ] && [ -s $H ]; then
  U=$(sed -n 1p $H | tr -cd 0-9)
  [ -n "$U" ] || { echo "BUSY $H is unreadable: nothing is submitted"; exit 75; }
  [ "$(date +%s)" -ge "$U" ] || { echo "BUSY hold until $(TZ=America/Toronto date -d @$U '+%H:%M EST'): $(sed -n 2p $H | cut -c1-160)"; exit 75; }
fi
# The two conditions of sulphur's hold of 12-09 (job 526): our stop path closes the device on a stop at any point,
# shown on a box of our own (STOPPATH beside this script: one line `STOPPATH: ok <commit>`, written only from a passed
# proof job), and sulphur's task 9912 is done. A clock alone is never a go. The third, the worker's /health, is read
# on the box by gate1598.sh right before the submit.
if [ "$MODE" != status ]; then
  grep -qE '^STOPPATH: ok [0-9a-f]{12}' $P/t1598/STOPPATH 2> /dev/null \
    || { echo "BUSY no proof yet that our stop path closes the device (no 'STOPPATH: ok <commit>' in $P/t1598/STOPPATH): nothing is submitted"; exit 75; }
  timeout 60 $TTP task sulphur show 9912 2> /dev/null | grep -qE '(^| )status: *done( |$)' \
    || { echo "BUSY sulphur's task 9912 does not read done: nothing is submitted"; exit 75; }
fi
case $MODE in
check|status) $TTP lock --shared $BOX -- $SSH $BOX $T/bin/gate1598.sh $MODE; exit $? ;;
submit) shift ;;
*) echo "check, status or submit"; exit 2 ;;
esac
[ $# -ge 2 ] && [ $# -le 5 ] || { echo "submit <tag> <budget s, 150..570> [<label> [<plan> [<file under tasks/>]]]"; exit 2; }
grep -qE '^- Exception to "Device jobs never run on a box serving users\.".*#4386' $P/harness/CHARTER.md \
  || { echo "BUSY the charter shows no exception of message id 4386 for a device job on a serving box: nothing is submitted"; exit 75; }
O=$(mktemp); $TTP occupancy $BOX --step test --fresh > $O 2>&1; rc=$?
if [ $rc != 0 ]; then echo "BUSY ttp occupancy $BOX rc $rc: $(head -c 200 $O | tr '\n' ' ')"; rm -f $O; exit 75; fi
rm -f $O
# The serving project's read-only warm-cover check, right before the submit (message id 5011): no pass, no submit.
W=$($P/harness/bin/fasth3-warm-cover $BOX); rc=$?
if [ $rc != 0 ]; then echo "BUSY warm-cover: $W"; exit 75; fi
echo "COVER $W"
# The same ssh call first reads the serving project's deploy mark on the box: present, nothing is submitted.
$TTP lock $BOX -- $SSH -o ServerAliveInterval=30 $BOX "if [ -e /etc/ltx-host/deploying ]; then echo 'BUSY /etc/ltx-host/deploying is present on $BOX: nothing is submitted'; exit 75; fi;" $T/bin/gate1598.sh submit "$@"
