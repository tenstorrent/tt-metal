#!/bin/bash
# table.sh: write TABLE.txt again from ROWS.jsonl and MOVE.jsonl (its header lines are kept; a failed run leaves the old file)
set -eo pipefail
cd /home/smarton/fasth3/tt-metal
PY=/home/smarton/fasth3/data/t1124/venv-ref/bin/python; O=/home/smarton/fasth3/private/erosmax-wobble-seeds; D=/home/smarton/fasth3/data/t1360; T=tt-project/t1360
{ sed '/^==/,$d' $O/TABLE.txt | grep -v '^written again ' || true
  echo "written again $(TZ=America/Los_Angeles date '+%H:%M PST %m-%d') from $(wc -l < $D/ROWS.jsonl) rows"
  $PY -I -B $T/table1360.py $D/ROWS.jsonl A S X M L B T; echo
  echo "== E beside, not the rule: the change's energy at latent starts against plain frames on moving clips"
  $PY -I -B $T/moving1360.py table $D/MOVE.jsonl; } > $O/TABLE.txt.tmp 2> $O/TABLE.err
mv $O/TABLE.txt.tmp $O/TABLE.txt; echo "TABLE $(wc -l < $O/TABLE.txt) lines"
