#!/bin/bash
# t790 wake probe (read-only, model-free). Exit 0 when the eros.plan chain ended (it follows the FastH3 chain and
# ends with post790.sh over both models), or a driver (chain790c, after790) died without its marker; 1 while they run.
P=/home/smarton/fasth3/tt-metal/tt-project; C=/home/smarton/fasth3/data/t790/chain
if [ -e $C/eros.done ]; then echo "t790: both blx04 chains ended (fasth3 rc $(cat $C/batch.done 2>/dev/null), eros4 rc $(cat $C/eros.done))"; exit 0; fi
if [ -e $P/state/runs/3038/after790.rc ]; then echo "t790: the after790 driver ended (rc $(cat $P/state/runs/3038/after790.rc)) without eros.done"; exit 0; fi
if [ -e $P/state/runs/3028/chain790c.rc ] && [ ! -e $C/batch.done ]; then echo "t790: chain790c ended (rc $(cat $P/state/runs/3028/chain790c.rc)) without batch.done"; exit 0; fi
echo "t790: waiting on blx04: $(tail -1 $C/batch.results 2>/dev/null | cut -c1-90) | $(tail -1 $C/eros.results 2>/dev/null | cut -c1-90)"; exit 1
