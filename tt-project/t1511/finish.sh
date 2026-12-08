#!/bin/bash
# t1511: the one step left. Start the end-of-task checks detached, then write the waiting hand-off
# whose on_pass is the final hand-off (tt-project/t1511/checks-wait-handoff.json). Run inside a worker run.
set -euo pipefail
W=/home/smarton/fasth3/tt-metal/tt-project/worktrees/t1511
TTP=/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp
: "${TTP_RUN_DIR:?run this inside a worker run}"
cd "$W"
test -z "$(git status --porcelain)" || { echo "finish.sh: worktree not clean, commit first"; exit 2; }
"$TTP" checks --detach > "$TTP_RUN_DIR/checks-start.out" 2>&1 || { tail -n 5 "$TTP_RUN_DIR/checks-start.out"; exit 3; }
tail -n 3 "$TTP_RUN_DIR/checks-start.out" | cut -c1-300
TTP="$TTP" python3 - <<'PY'
import json, os
R = os.environ['TTP_RUN_DIR']
d = json.load(open('tt-project/t1511/checks-wait-handoff.json'))
d['retry_when'] = d['retry_when'].replace('@TTP@', os.environ['TTP']).replace('@RUN_DIR@', R)
json.dump(d, open(R + '/result.json', 'w'), indent=1)
print('finish.sh: wrote', R + '/result.json', 'status', d['status'], 'retry_when', d['retry_when'])
PY
