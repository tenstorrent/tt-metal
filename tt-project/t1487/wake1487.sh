#!/bin/bash
# wake1487.sh: retry_when probe of task 1487, model-free, read-only, run from the project root.
# Exit 0 when step1487.sh has a step to do (a push ended, or a push can be started), 1 while it waits.
D=$(cd "$(dirname "$0")" && pwd); TTP=/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp
SPILL=/home/smarton/fasth3/tt-metal/tt-project/harness/bin/fasth3-checks-spill-pre
LOCKF="/home/smarton/fasth3/tt-metal/tt-project/state/locks/push:origin%2Fltx-rt.0.lock"
held() {  # exit 0 when another task's live push holds the ltx-rt push lock (read-only)
  python3 -I -c 'import json,os,sys
try: d=json.load(open(sys.argv[1]))
except Exception: sys.exit(1)
pid=d.get("pid")
sys.exit(0 if pid and os.path.exists("/proc/%s" % pid) and str(d.get("task_id"))!="1487" else 1)' "$LOCKF"
}
would_run() { [ "$(cut -d. -f1 /proc/loadavg)" -lt 26 ] || { ! held && timeout 40 $SPILL yyz2-d26u02 >/dev/null 2>&1; }; }
for N in 1 2; do
  grep -q '^obligation ' $D/notes$N.sent 2>/dev/null && continue
  if [ -s $D/push$N.marker ]; then
    out=$($TTP push --result "$(cat $D/push$N.marker)" 2>&1); rc=$?
    # a push that lost its 900 s turn on the push lock (exit 75) or was withdrawn with `ttp push --stop`
    # (no state file left) is started again by step1487.sh
    case "$out" in
      *"not pushed (exit 75)"*|*"no detached push marker"*) ;;
      *) [ $rc = 0 ] && { echo "task 1487: push $N ended"; exit 0; }
         echo "task 1487: waiting on push $N to ltx-rt"; exit 1;;
    esac
  fi
  # A push is started (again) only when its checks would run, so a wake is not spent on a push that parks:
  # blx04's load is under the gate (checks.load_guard, 32 cores), or the spill host takes checks and no other
  # push holds the ltx-rt push lock (a held lock parked at the gate would cost ours its 900 s turn).
  would_run || { echo "task 1487: waiting on push $N to ltx-rt"; exit 1; }
  $TTP push --free >/dev/null 2>&1 && bash $D/gh1487.sh >/dev/null && { echo "task 1487: GitHub answers from blx04 and push $N is not started"; exit 0; }
  echo "task 1487: waiting on push $N to ltx-rt"; exit 1
done
echo "task 1487: both pushes landed and their notes are sent"; exit 0
