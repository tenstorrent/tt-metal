#!/bin/bash
# Task 1942: at 21:15 PST (Quad's tray test on yyz2-c21u08 ends) send the leaf-build jobs there, unless the blx04 chain
# has already submitted its last step (voice): then the fallback is not needed (coordinator update 20:51 PST 12-15).
# Detach: ttp detach c21build --idle-ok "waits on the yyz2-c21u08 broker" --step none -- <this file>
D=/home/smarton/fasth3/data/t1942; W=/home/smarton/fasth3/tt-metal/tt-project/worktrees/t1942
QB=/mnt/raid/smarton/fasth3-c21u08/t1942
until [ "$(TZ=America/Los_Angeles date +%H%M)" -ge 2115 ] && [ "$(TZ=America/Los_Angeles date +%H)" -lt 12 ]; do sleep 20; done
if grep -q 'voice.1: submitted' $D/chain.log 2>/dev/null; then echo "$(date) blx04 chain is in its last step: c21u08 build not sent"; exit 0; fi
exec $W/tt-project/t1942/c21/chain1942c.sh cb build:bash,$QB/bin/job1942c.sh,build,build,c21b.env:8:"ErosMax leaf build (task 1942)"
