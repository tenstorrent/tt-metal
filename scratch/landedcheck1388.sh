#!/bin/bash
# Task 1388: waits for chain c1388landed (blx04 job 288, the head test of the landed head), runs the head check
# and posts the rows note. Started with ttp detach; it writes only its own output file and the note.
set -u
ROOT=/home/smarton/fasth3/tt-metal
WT=$ROOT/tt-project/worktrees/t1388
RC=$ROOT/tt-project/state/runs/5062/c1388landed.rc
OUT=/home/smarton/fasth3/data/t1388/out/q7am/HEADCHECK.txt
HEAD=71afe9c2c8b117ff101fdb7cd53a928335fcd8b8
while [ ! -e "$RC" ]; do sleep 30; done
cd "$WT" || exit 1
mkdir -p "$(dirname "$OUT")"
"$ROOT/python_env/bin/python" scratch/headcheck1388.py "$HEAD" q7am > "$OUT.tmp" 2>&1
echo "headcheck rc $? | chain rc $(cat "$RC" 2>/dev/null) | $(TZ=America/Los_Angeles date '+%H:%M %Z %m-%d')" >> "$OUT.tmp"
VERDICT=$(grep -o '^HEADCHECK [a-z]*' "$OUT.tmp" | tail -1)
ROWS=$(grep -E ': (tree |no record)' "$OUT.tmp" | sed -E 's/ \| sigmas \[[^]]*\]/ |/; s/ \(want [^)]*\)//' | tr '\n' ';' | cut -c1-1500)
ttp note "ROWS olderos-h3c-headtest-landed (posted by task 1388's own script when the job ended; the worker reads it at its next wake): ${VERDICT:-HEADCHECK not printed}. blx04 job 275 tested 1f9728c08566 (our two commits before ltx-rt took https://github.com/tenstorrent/tt-metal/commit/c66a4ba22f62, not ours); blx04 job 288 tested the landed head https://github.com/tenstorrent/tt-metal/commit/71afe9c2c8b1. Against the clips of jobs 263 and 245, rendered before c66a4ba22f62 (h3t = plain 3-forward request, svr = served 4-forward request): $ROWS Full lines: $OUT" >> "$OUT.tmp" 2>&1
echo "note rc $?" >> "$OUT.tmp"
mv "$OUT.tmp" "$OUT"
