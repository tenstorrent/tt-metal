#!/bin/bash
# eqchain1745.sh: the Flash arms first (their note is due first), then the rest of the equal-encode rows.
D=/home/smarton/fasth3/tt-metal/tt-project/t1745
SET=flash bash $D/eqenc1745.sh; SET=flash bash $D/eqmeas1745.sh
SET=rest bash $D/eqenc1745.sh; SET=rest bash $D/eqmeas1745.sh
echo "EQCHAIN-END $(TZ=America/Los_Angeles date '+%H:%M:%S PST')"
