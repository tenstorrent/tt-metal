#!/bin/bash
# progx1418.sh: task #1418's progress lines for order o569 while the control job (chain x) waits in blx04's broker
# line. Read-only on the broker (one status read a minute). Posts `ttp obligation progress o569` with the job's state
# as read: at its start, when the job leaves the line, and at the latest every 100 minutes. Ends once post.x.done or the
# chain's rc file exists, or after 8 hours. It starts no job and changes nothing on the box.
D=$(cd "$(dirname "$0")" && pwd)
RUN=${1:?run folder}
end=$(( $(date +%s) + 28800 )); last=0; prev=
while test "$(date +%s)" -lt "$end"; do
  test -e "$D/post.x.done" && break
  test -e "$RUN/go1418x2.rc" && break
  id=$(awk '$2=="job"{id=$3} END{print id}' "$D/x.state" 2>/dev/null)
  st=
  if test -n "$id"; then st=$(tt-device-mcp status -j "$id" 2>/dev/null | awk '/^Status:/{print $2; exit}'); fi
  now=$(date +%s)
  if test -n "$st" && { test "$st" != "$prev" || test $(( now - last )) -ge 6000; }; then
    ttp obligation progress o569 "t1418 control job (chain x; scenes ex1 and ex6, arm S, seeds 44, 42, 43): blx04 job $id is $st, read $(TZ=America/Los_Angeles date '+%H:%M PST'); state file tt-project/t1418/x.state" > /dev/null 2>&1 || true
    last=$now; prev=$st
  fi
  sleep 60
done
