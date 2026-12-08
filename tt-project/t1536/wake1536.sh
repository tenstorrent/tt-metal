#!/bin/bash
# task 1536's wake check while its chain is stopped (coordinator update of 18:26 EST 12-08): one read-only look at
# yyz2-c31u02 and yyz2-d30u08; exit 0 when one reads free, 1 with one fixed line while neither does. It starts nothing.
exec bash /home/smarton/fasth3/tt-metal/tt-project/t1536/bean/go1536.sh --probe
