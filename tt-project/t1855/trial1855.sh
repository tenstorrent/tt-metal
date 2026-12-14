#!/bin/bash
# tt-project/t1855/trial1855.sh: the one trial list of task 1855 through the broker route of fasth3-score --device
# (yyz2-c21u08), then its table beside task 1758's CPU rows. Run under `ttp detach`.
T=$(cd "$(dirname "$0")" && pwd)
P=$(dirname "$T")
rc=0
TTP_TASK_ID=1855 "$P/harness/bin/fasth3-score" --device --list "$T/t1855-trial.list" || rc=$?
python3 "$T/rows1855.py" "$P" > "$T/trial-table.txt.new" 2>&1 && mv "$T/trial-table.txt.new" "$T/trial-table.txt"
echo "trial rc $rc"
exit $rc
