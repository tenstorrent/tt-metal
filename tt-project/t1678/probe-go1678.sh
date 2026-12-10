#!/bin/bash
# probe-go1678.sh: the wait before step 4's chain. Exit 0 once yyz2-c31u02's lock is no longer paused (the coordinator
# lifts the pause when it passes on Quad's back note), or after 03:00 EST 12-10 (then the wake says the pause still
# stands and waits again); else exit 1 with one fixed line. Read-only.
TTP=/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp
out=$(timeout 40 $TTP lock --probe yyz2-c31u02 2>&1); rc=$?
case "$rc:$out" in
  *paused*) ;;
  0:*|75:*) echo "GO1678: yyz2-c31u02 is not paused (probe rc=$rc)"; exit 0 ;;
esac
if [ "$(date +%s)" -ge "$(TZ=America/Toronto date -d '2026-12-10 03:00:00' +%s)" ]; then
  echo "GO1678: past 03:00 EST 12-10 and yyz2-c31u02 is still paused or gave no answer"; exit 0
fi
echo "GO1678 not yet"; exit 1
