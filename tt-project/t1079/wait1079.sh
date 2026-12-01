#!/bin/bash
# t1079 wait probe: exit 0 when the base H3 rerun chain (chain1079b, run 3923) has ended, whatever its outcome; else 1.
# Read-only. (The first chain, chain1079, ended 00:34 PST 12-01: job 835 kept no base clip, see NOTES.md.)
D=/home/smarton/fasth3/tt-metal/tt-project/t1079
RC=/home/smarton/fasth3/tt-metal/tt-project/state/runs/3923/chain1079b.rc
out=$(/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp detach --check $RC 2>&1); rc=$?
case $rc in
  0|4) echo "t1079: base rerun chain ended (check $rc; chain's own code $(cat $D/chain1079b.done 2>/dev/null || echo none)): $(tail -n 1 $D/chain1079b.results 2>/dev/null | cut -c1-120)"; exit 0 ;;
  1) echo "t1079: waiting on the base H3 rerun (chain1079b, blx04 broker): $(tail -n 1 $D/chain1079b.log 2>/dev/null | cut -c1-120)"; exit 1 ;;
  *) echo "t1079: detach check answered $rc: $out" | cut -c1-200; exit $rc ;;
esac
