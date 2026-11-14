#!/bin/bash
# t648 round r4 (2026-11-13 19:45 PST, coordinator update 19:35): head d5fb872bf6e = d37966fe021 rebased onto origin/ltx-rt
# 48aa8e0d444 (#647; 47b6cd287ae dropped as a duplicate of e3c042599ed). On 47b6cd287ae the eros units failed: the test
# builds with warmup=False and traces audio, which needs 48aa8e0d444's eager warm. Turbo a/b cells (jobs 696/701/706/710) stand.
# Incremental release build, CPU tests, then eros a/b, release-on and e2e-on on this head.
# Launch: ttp detach chain648r4 --cores 32 -- bash /home/smarton/fasth3/tt-metal/tt-project/t648/r4.sh
D=/home/smarton/fasth3/tt-metal/tt-project/t648
rm -f $D/build648.r4.rc
bash $D/build648.sh > $D/build648.r4.log 2>&1; echo $? > $D/build648.r4.rc
BUILD_RC=$D/build648.r4.rc CHAIN_ROUND=r4 CHAIN_MODES='eros-off-a eros-on-a eros-off-b eros-on-b release-on e2e-on' exec bash $D/chain648.sh
