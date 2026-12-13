#!/bin/bash
# Wake probe of task 1725: 0 once chain1725 and the split fallback after it have ended (any outcome) or after 23:30 PST 12-12; else 1.
Q=/home/smarton/fasth3/data/t1722
{ [ -e $Q/chain-split2.done ] || [ "$(date +%s)" -ge 1797147000 ]; } && { echo "t1725: chain1725 ended or time bound"; exit 0; }
echo "t1725: waits on the blx04 jobs (split, pair, device case, served-order pair)"; exit 1
