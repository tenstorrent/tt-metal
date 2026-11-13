#!/bin/bash
# t650 wake probe: exit 0 once the checks, the 3528 driver and the fix driver have all ended (any result); 1 before.
R=/home/smarton/fasth3/tt-metal/tt-project/state/runs/2536
for f in checks.rc drive650.rc drive650fix.rc; do [ -s $R/$f ] || exit 1; done
exit 0
