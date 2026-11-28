#!/bin/bash
# t985 step 6: run once the code commit is on origin/ltx-rt (by the run that lands it, or a wake of task 985).
# Sends the landed note, the note to sulphur (sulphur-note.txt) and the gap-table row; files order o176's receipt.
# Safe to run twice: /home/smarton/fasth3/data/t985/after-land.done marks each step done.
# Exit 1: the commit is not on origin/ltx-rt yet.
set -uo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; D=$(cd "$(dirname "$0")" && pwd); M=/home/smarton/fasth3/data/t985/after-land.done
SUBJECT='minimax_h3: low-res first steps on by default for 10Eros-Max v1.0 Turbo 10 s at 4 forwards'
cd /home/smarton/fasth3/tt-metal || exit 2
git fetch -q origin ltx-rt || { echo "[t985] fetch failed"; exit 1; }
sha=$(git log origin/ltx-rt -300 --format='%H %s' | awk -v s="$SUBJECT" 'substr($0, 42) == s {print $1; exit}')
[ -n "$sha" ] || { echo "[t985] not on origin/ltx-rt yet"; exit 1; }
git show "$sha" -- models/tt_dit/pipelines/minimax_h3/pipeline_minimax_h3.py | grep -q '^+    (EROS_MAX_V1_TURBO, 72, 48, 84, 4): (2, "2/3"),' \
  || { echo "[t985] $sha does not add the table row"; exit 2; }
when="seen there $(TZ=America/Los_Angeles date '+%H:%M PST %m-%d')"; s=${sha:0:11}; rc=0
step() {  # step NAME COMMAND...: once
  local name=$1; shift
  grep -qx "$name" $M 2>/dev/null && return 0
  if "$@"; then echo "$name" >> $M; else echo "[t985] $name failed"; rc=3; fi
}
step landed ttp note "landed: $s 10Eros-Max 10 s 4-forward low-res default ($when; blx04 job 158: 8.32 s off, 6.64 s on)"
step sulphur ttp note --to sulphur "$(sed -e "s/@SHA@/$s/" -e "s/@WHEN@/$when/" $D/sulphur-note.txt)"
step gap-row $P/harness/bin/fasth3-gap-row low-res 1.69 $sha 985
step receipt ttp obligation receipt o176 "$s on origin/ltx-rt ($when); blx04 job 158 passed the four cells (state/runs/3506/proof985.json); sulphur told"
echo "[t985] after-land: sha=$sha rc=$rc done: $(tr '\n' ' ' < $M 2>/dev/null)"
exit $rc
