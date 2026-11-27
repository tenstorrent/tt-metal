#!/bin/bash
# t790 wake probe (read-only, model-free). Exit 0 when the eros.plan chain ended (it follows the FastH3 chain and
# ends with post790.sh over both models), or a driver (chain790c, after790) is gone without its marker; 1 while they run.
P=/home/smarton/fasth3/tt-metal/tt-project; C=/home/smarton/fasth3/data/t790/chain
if [ -e $C/eros.done ]; then echo "t790: both blx04 chains ended (fasth3 rc $(cat $C/batch.done 2>/dev/null), eros4 rc $(cat $C/eros.done))"; exit 0; fi
if [ ! -e $C/batch.done ]; then
  ttp detach --check $P/state/runs/3028/chain790c.rc >/dev/null 2>&1; r=$?
  [ $r -eq 1 ] || { echo "t790: chain790c is gone (check rc $r) without batch.done"; exit 0; }
fi
ttp detach --check $P/state/runs/3038/after790.rc >/dev/null 2>&1; r=$?
[ $r -eq 1 ] || { echo "t790: the after790 driver is gone (check rc $r) without eros.done"; exit 0; }
echo "t790: waiting on blx04: $(tail -1 $C/batch.results 2>/dev/null | cut -c1-90) | $(tail -1 $C/eros.results 2>/dev/null | cut -c1-90)"; exit 1
