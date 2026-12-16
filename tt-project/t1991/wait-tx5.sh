#!/bin/bash
# exit 0 once a tx5 CPU rescore line is posted by task 1971, or at 11:49 PST (30 min after the device check passed)
P=/home/smarton/fasth3/tt-metal/tt-project/state/runs/7999/progress.md
if grep -qiE '^(tx5|.*tx5 \(.*\): .*(pass|miss|under))' $P && sed -n '117,$p' $P | grep -qE 'tx5'; then echo "tx5 CPU line posted"; exit 0; fi
test "$(date +%s)" -ge 1797450540 && { echo "11:49 PST reached"; exit 0; }
echo "waiting for tx5 CPU rescore line or 11:49 PST"; exit 1
