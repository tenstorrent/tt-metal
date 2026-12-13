#!/bin/bash
# Wake probe of task 1725: 0 once the device case's chain has ended (any outcome) or after 23:30 PST 12-12; else 1.
Q=/home/smarton/fasth3/data/t1722
{ [ -e $Q/chain-devtest.done ] || [ "$(date +%s)" -ge 1797233400 ]; } && { echo "t1725: chains ended or time bound"; exit 0; }
echo "t1725: waits on the blx04 jobs (split, pair, device case)"; exit 1
