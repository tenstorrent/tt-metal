#!/bin/bash
# cliff_cells_run_v1.sh RUNDIR [shallow|deep|all]: the cell list of the D-804 cliff probe against the v19 window's server.  Stops at the first failed cell (the server is then inspected, never reset).
O=$1; WHICH=${2:-all}; LOG=$(cat $O/server_log_path.txt); D=$(dirname $0); R=$O/cells.jsonl
run() { nice -n 19 taskset -c 4-7,12-15 /home/ttuser/ssinghal/serving/venv/bin/python -I $D/cliff_cells_v1.py --log $LOG --out $R --cell "$@" || { echo "CELL FAILED: $1"; exit 1; }; }
if [ $WHICH != deep ]; then
 run s33 --quota 3,3; run s42 --quota 4,2; run s43 --quota 4,3; run s34 --quota 3,4; run s44 --quota 4,4; run s11 --quota 1,1; run s22 --quota 2,2
 run s10 --quota 1,0; run s40 --quota 4,0; run s41 --quota 4,1; run s30 --quota 3,0
fi
if [ $WHICH != shallow ]; then
 for dc in 36000 143000; do for q in 1,0 2,2 3,3 4,3 4,4; do run d${dc}_${q/,/} --quota $q --depth-chars $dc --rounds 100 --timeout 2400; done; done
fi
echo CELLS DONE
