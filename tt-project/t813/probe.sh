#!/bin/bash
# t813 wake probe (read-only, model-free): exit 0 once the blx04 chain ended (ab.done, or its detach rc file), 1 while
# it waits or runs.
P=/home/smarton/fasth3/tt-metal/tt-project
[ -e $P/t813/ab.done ] && { echo "t813 chain ended (rc $(cat $P/t813/ab.done)): $(tail -1 $P/t813/ab.results 2>/dev/null)"; exit 0; }
[ -e $P/state/runs/3075/chain813.rc ] && { echo "t813 chain driver ended without ab.done (rc $(cat $P/state/runs/3075/chain813.rc))"; exit 0; }
echo "waiting: t813 two-arm blx04 job ($(tail -1 $P/t813/ab.results 2>/dev/null || echo not ended yet); rows $(cat /home/smarton/fasth3/data/t813/out/ab/results.jsonl 2>/dev/null | wc -l))"; exit 1
