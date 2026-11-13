#!/bin/bash
# t650 wake probe: exit 0 once the checks (run 2536) and both relaunched drivers (run 2553: 3528 and fix) have ended (any result); 1 before.
C=/home/smarton/fasth3/tt-metal/tt-project/state/runs/2536; D=/home/smarton/fasth3/tt-metal/tt-project/state/runs/2553
[ -s $C/checks.rc ] || exit 1
for f in drive650.rc drive650fix.rc; do [ -s $D/$f ] || exit 1; done
exit 0
