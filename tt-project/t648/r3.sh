#!/bin/bash
# t648 round r3 (2026-11-13 16:30 PST): head rebased onto origin/ltx-rt 34e6943a5b7 (d37966fe021, without #647's c06bef22682).
# Incremental release build (the tree now has #645's conv3d C++), then chain648.sh with the r3 units.
# Launch: ttp detach chain648r3 --cores 32 -- bash /home/smarton/fasth3/tt-metal/tt-project/t648/r3.sh
D=/home/smarton/fasth3/tt-metal/tt-project/t648
rm -f $D/build648.r3.rc
bash $D/build648.sh > $D/build648.r3.log 2>&1; echo $? > $D/build648.r3.rc
BUILD_RC=$D/build648.r3.rc CHAIN_ROUND=r3 exec bash $D/chain648.sh
