#!/bin/bash
# t650 wake probe: exit 0 once the checks on 147a4d43784 (run 2566) and the 3528 driver (run 2553) and the rebased fix driver (run 2566) have ended (any result); 1 before.
C=/home/smarton/fasth3/tt-metal/tt-project/state/runs/2566; D=/home/smarton/fasth3/tt-metal/tt-project/state/runs/2553; F=/home/smarton/fasth3/tt-metal/tt-project/state/runs/2566
[ -s $C/checks.rc ] || exit 1
[ -s $D/drive650.rc ] && [ -s $F/drive650fix.rc ] || exit 1
exit 0
