#!/bin/bash
# t1001 step 5: run once the code commit is on origin/ltx-rt (by a wake of task 1001, or as its push wait's
# on_pass_cmd). Sends the landed note, the note to sulphur (sulphur-note.txt, filled from the job's results) and the
# gap-table row. Safe to run twice: /home/smarton/fasth3/data/t1001/after-land.done marks each step done.
#   after-land.sh <tested commit> <blx04 job id>
# The gap-table row `low-res` holds one number, and a new call replaces it: it gets the whole low-res saving on this
# clip (off minus first 3, this job), not only the part against the first 2 (t985 had put 1.69 s there, off minus
# first 2).
# Exit 1: the commit is not on origin/ltx-rt yet.
set -uo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t1001
M=$R/after-land.done; TESTED=${1:?tested commit}; JOB=${2:?job id}
SUBJECT='minimax_h3: 10Eros-Max v1.0 Turbo 10 s text clips at 4 forwards run their first 3 at 896x512 by default'
cd /home/smarton/fasth3/tt-metal || exit 2
git fetch -q origin ltx-rt || { echo "[t1001] fetch failed"; exit 1; }
sha=$(git log origin/ltx-rt -300 --format='%H %s' | awk -v s="$SUBJECT" 'substr($0, 42) == s {print $1; exit}')
[ -n "$sha" ] || { echo "[t1001] not on origin/ltx-rt yet"; exit 1; }
git show "$sha" -- models/tt_dit/pipelines/minimax_h3/pipeline_minimax_h3.py | grep -q '^+    (EROS_MAX_V1_TURBO, 72, 48, 84, 4): (3, "2/3"),' \
  || { echo "[t1001] $sha does not set the table row"; exit 2; }
read -r S3 S2 S0 D32 D30 <<< "$(python3 $D/sum1001.py $R/out/${TESTED:0:12}/results.jsonl | python3 -c '
import json, sys
d = json.load(sys.stdin)
print("%.2f %.2f %.2f %.2f %.2f" % (d["3"]["clip_s"], d["2"]["clip_s"], d["0"]["clip_s"], d["saved_s"]["3 against 2"], d["saved_s"]["3 against 0"]))')"
[ -n "${D30:-}" ] || { echo "[t1001] no clip seconds in $R/out/${TESTED:0:12}/results.jsonl"; exit 2; }
when="seen there $(TZ=America/Los_Angeles date '+%H:%M PST %m-%d')"; s=${sha:0:11}; rc=0
step() {  # step NAME COMMAND...: once
  local name=$1; shift
  grep -qx "$name" $M 2>/dev/null && return 0
  if "$@"; then echo "$name" >> $M; else echo "[t1001] $name failed"; rc=3; fi
}
step landed ttp note "landed: $s 10Eros-Max v1.0 Turbo 10 s text at 4 forwards: first 3 at 896x512 by default ($when; blx04 job $JOB: $S0 s off, $S2 s first 2, $S3 s first 3)"
step sulphur ttp note --to sulphur "$(sed -e "s/@SHA@/$s/" -e "s/@WHEN@/$when/" -e "s/@JOB@/$JOB/" -e "s/@S0@/$S0/" -e "s/@S2@/$S2/" -e "s/@S3@/$S3/" -e "s/@D32@/$D32/" $D/sulphur-note.txt)"
step gap-row $P/harness/bin/fasth3-gap-row low-res $D30 $sha 1001
echo "[t1001] after-land: sha=$sha rc=$rc done: $(tr '\n' ' ' < $M 2>/dev/null)"
exit $rc
