#!/bin/bash
# Task 1946: resend the 12-13 tree run (job 974 failed: driver read a switch name that tree lacks, fixed with getattr) after chain-c ends.
while [ ! -e /home/smarton/fasth3/data/t1946/chain-c.done ]; do sleep 30; done
exec bash /home/smarton/fasth3/tt-metal/tt-project/t1946/chain1946.sh chain-e "o-1213:-:6f-af,1p-af:3"
