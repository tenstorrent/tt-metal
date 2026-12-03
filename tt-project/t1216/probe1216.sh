#!/bin/bash
# probe1216.sh [<clips, default 4>]: read-only wait probe of task #1216's chain. Exit 0 once a finished job has left
# that many clips kept and its after-job step (STATE.txt, D rows) has run, or the detached chain has ended (whatever
# its outcome); 1 while it waits.
D=/home/smarton/fasth3/tt-metal/tt-project/t1216
R=/home/smarton/fasth3/data/t1216/out/hfhc; RC=/home/smarton/fasth3/tt-metal/tt-project/state/runs/4451/hfchain2.rc
n=$(ls $R/*-k[1-8].json 2>/dev/null | grep -c . || true)
if [ -f "$RC" ]; then echo "task #1216 chain ended (rc $(head -c 20 "$RC")): $n of 8 clips kept"; exit 0; fi
# clips kept at the end of the last finished job; a line after its own line means its after-job step has run
c=$(awk '/^hfc\.[0-9]+ job=/ { c = 0; for (i = 1; i + 2 <= NF; i++) if ($(i + 1) == "clips" && $(i + 2) == "kept") c = $i; after = 0; next }
  { after = 1 } END { print (after ? c + 0 : 0) }' $D/hfc.results 2>/dev/null)
if [ "${c:-0}" -ge "${1:-4}" ]; then echo "task #1216: a finished job left $c of 8 clips kept ($n now)"; exit 0; fi
echo "task #1216 waits on its blx04 chain (broker): $n of 8 clips kept, needs ${1:-4} at a job's end"; exit 1
