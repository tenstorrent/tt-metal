#!/bin/bash
# measure1048r4.sh: measure row 4's exports (score1048l.py measure with T1048_ROW=r4), a few files a call on one
# scoring place (harness/bin/fasth3-score). Resumable: a clip already in measures.jsonl is skipped.
# Run detached: ttp detach --step none <name> -- bash /abs/path/t1048/measure1048r4.sh
cd "$(dirname "$0")/.." || exit 1
while :; do
  env T1048_ROW=r4 T1048_MAX=3 harness/bin/fasth3-score --py t1048/score1048l.py measure 0/1; rc=$?
  [ $rc = 3 ] || break
done
echo "measure1048r4: ended $(TZ=America/Los_Angeles date '+%H:%M PST') rc=$rc"
exit $rc
