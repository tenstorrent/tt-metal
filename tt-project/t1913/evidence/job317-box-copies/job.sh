#!/bin/bash
# templates/broker-box/job.sh: the box side of a FastH3 device job on a broker box (yyz2-d30u08, yyz2-c21u08,
# yyz2-d35u02; task 1848, from task 1833's kit, project-root commit 2332a72cf86b). send.sh copies it to the box and
# gives it to tt-buddy's broker as the job's command:
#   bash <q>/job.sh run <tag> <budget s, 60..570> <q> -- <command ...>
# Why a wrapper: the broker resets the mesh and holds the box about 4 minutes after ANY job that ends without exit 0
# (seen 21:56 PST 12-13 on yyz2-d30u08: task 1833's job 008 ended 75 after 5.8 s; its `run-bg --help`: "Returning 0
# (on its own or on SIGTERM) means no check and no reset"). So this script ends 0 for the broker when the command
# stopped on time (7) or opened nothing (75), and writes the true code and the real seconds to <q>/rc/<tag>
# (`<code> <seconds>`; `running <epoch>` while it runs) for the sender. A real failure still ends non-zero: the
# broker's check after it is wanted.
# Codes of the command (the kit's own): 0 done; 7 stopped on time, send again and it goes on from its checkpoint;
# 75 nothing opened; anything else a failure. The command gets BROKER_JOB_DEADLINE (epoch seconds) and stops itself
# before it with 7; at the budget this script sends it SIGTERM once (never SIGKILL, no reset, no sudo) and waits.
# The same on the broker's SIGTERM. A command that dies of the signal keeps its code (143): the broker then checks.
# Holders: no look at other accounts' processes by name. The broker runs one device job at a time, with every
# account's jobs in one queue (`tt-device-mcp status`), and every project's device job on these boxes goes through
# it (message id 5651), so a tool's name in another account's command line says nothing about the chips (job 008 was
# stopped by exactly that: a health loop with a chip tool's name deep in its arguments). What stays is exact: a
# process of our own account, not this job or its parents, that has /dev/tenstorrent open (a leftover of ours the
# broker cannot know): 75, nothing opened. A file HOLD or NOT-USABLE in <q> or the lane folder above it: 75 too.
set -u
[ "${1:-}" = run ] && [ $# -ge 6 ] && [ "$5" = -- ] || { echo "usage: job.sh run <tag> <budget 60..570> <q> -- <command ...>" >&2; exit 2; }
TAG=${2//[!A-Za-z0-9._-]/} BUDGET=$3 Q=$4
shift 5
[[ $BUDGET =~ ^[0-9]+$ ]] && [ "$BUDGET" -ge 60 ] && [ "$BUDGET" -le 570 ] || { echo "job.sh: budget $BUDGET: 60..570 s (the broker's -t is 600 at most)" >&2; exit 2; }
[ -n "$TAG" ] && [ -d "$Q" ] || { echo "job.sh: no tag or no folder $Q" >&2; exit 2; }
mkdir -p "$Q/rc" || exit 2
T0=$(date +%s) RC=$Q/rc/$TAG
echo "running $T0" > "$RC"
end() { # the true code and the real seconds for the sender; 0 for the broker on 7 and 75
  local c=$?
  trap - EXIT TERM INT
  local s=$(($(date +%s) - T0))
  echo "$c $s" > "$RC.new" && mv "$RC.new" "$RC"
  echo "end $TAG rc $c after $s s"
  case $c in 7 | 75) exit 0 ;; esac
  exit "$c"
}
trap end EXIT
told=
stop() { # stop <why>: before the command started nothing is open (75); after, SIGTERM to it, once
  local p=${!:-}
  [ -n "$p" ] || { echo "$1 before the command started: nothing opened"; exit 75; }
  [ -n "$told" ] || { told=1; echo "$1: SIGTERM to the command (pid $p), once"; kill -TERM "$p" 2> /dev/null; }
}
trap 'stop "the broker asks the job to end"' TERM INT
for f in "$Q/HOLD" "$Q/NOT-USABLE" "$(dirname "$Q")/HOLD" "$(dirname "$Q")/NOT-USABLE"; do
  [ ! -e "$f" ] || { echo "not started, nothing opened: $f exists: $(head -c 200 "$f" 2> /dev/null)"; exit 75; }
done
mine=" $$ " p=$$
while [ "$p" -gt 1 ] 2> /dev/null; do p=$(awk '{print $4}' "/proc/$p/stat" 2> /dev/null) || break; mine+="$p "; done
for p in $(find /proc/[0-9]*/fd -maxdepth 1 -lname '/dev/tenstorrent*' 2> /dev/null | cut -d/ -f3 | sort -u); do
  [ -O "/proc/$p" ] && [[ $mine != *" $p "* ]] || continue
  echo "not started, nothing opened: a process of our own account has the device open: $p $(tr '\0\n' '  ' < "/proc/$p/cmdline" 2> /dev/null | cut -c1-110)"
  exit 75
done
export BROKER_JOB_DEADLINE=$((T0 + BUDGET)) BROKER_JOB_TAG=$TAG
"$@" &
pid=$!
SECONDS=0
while kill -0 "$pid" 2> /dev/null; do # a poll, so no timer process outlives the job and holds its output open
  [ $SECONDS -lt "$BUDGET" ] || stop "the budget of $BUDGET s is used up"
  sleep 1
done
wait "$pid"
exit $?
