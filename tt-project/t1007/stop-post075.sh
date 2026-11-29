#!/bin/bash
# t1007: run 3585's post1007 job scores the two cells rendered on the 0.75 Mystic file (p4, p8), then would wait 14 h
# for labels whose chain was stopped (user msg 1613). This waits for p8's post steps and stops it. Gives up after 4 h.
G=/home/smarton/fasth3/tt-metal; P=/home/smarton/fasth3/data/t1007/post; RC=$G/tt-project/state/runs/3585/post1007.rc
END=$(($(date +%s) + 4 * 3600))
until [ -e $P/p8.done ] || [ -e $RC ]; do [ "$(date +%s)" -lt $END ] || { echo "p8.done did not come in 4 h"; exit 3; }; sleep 60; done
[ ! -e $RC ] || { echo "post1007 already ended ($(cat $RC))"; exit 0; }
sleep 30
$G/tt-project/harness/bin/ttp detach --stop $RC --why "t1007: the 0.75 cells are scored (p4=$(cat $P/p4.done 2> /dev/null), p8=$(cat $P/p8.done)); its other labels never run (user msg 1613)"
python3 $G/tt-project/t1007/rowsq1007.py > /dev/null 2>&1 || true
