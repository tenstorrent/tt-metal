#!/bin/bash
# on_pass_cmd: start the chain once the 06:25 PST line has opened
cd /home/smarton/fasth3/tt-metal/tt-project/worktrees/t1510 || exit 1
exec ttp detach chain1510 --idle-ok "waits on the blx04 broker" -- bash tt-project/t1510/chain1510.sh 59c3debd2a7d 59c3debd2a7d
