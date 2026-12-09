#!/bin/bash
# t1597: the second proof job (update of 04:03 EST 12-09: the proof clip runs twice, READY needs both byte-equal).
# chain1597c (run 6147) was started before that update, from the chain script without the second proof label.
# This waits for its end and, when it ended 0, runs the chain script again with the same tags: the leaf-build
# label and the first proof label read as done on the box, so only the second proof job (tag q1c.., label
# flashon-f201r) is sent, by the same route (gate, occupancy, `ttp lock f201`, broker, preemptable, 600 s), and
# ROWS.txt is written again with both proof records. Sends nothing when chain1597c failed.
# Usage: ttp detach chain1597d --idle-ok "waits on the f201 broker" -- tt-project/t1597/chain1597d.sh
set -uo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project
RC=${T1597_FIRST_RC:-$P/state/runs/6147/chain1597c.rc}
echo "$(TZ=America/Toronto date '+%H:%M:%S EST') waiting for the end of chain1597c ($RC)"
while [ ! -s "$RC" ]; do sleep 10; done
rc=$(head -n 1 "$RC" | tr -dc '0-9')
echo "$(TZ=America/Toronto date '+%H:%M:%S EST') chain1597c ended rc=${rc:-?}"
[ "${rc:-1}" = 0 ] || { echo "CHAIN_FAIL first chain rc=${rc:-?}: no second proof job sent"; exit "${rc:-1}"; }
exec env T1597_GEN=c $P/t1597/chain1597.sh
