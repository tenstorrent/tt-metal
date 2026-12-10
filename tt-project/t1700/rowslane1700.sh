#!/bin/bash
# Task 1700: the picture rows of a pair IN PLACE on the lane host that rendered the clips, so the frames never cross
# the tunnel. A thin front of rows1700.sh (its head has the rules: the lane's exclusive lock, 540 s a hold, exit 7 =
# run the same command again, exit 75 = ttp occupancy says stay off).
#   rowslane1700.sh <yyz2-c21u08|yyz2-d30u08> <ARM label> <BASE label> <case>
#   rowslane1700.sh <lane> --stop <ARM label> <BASE label>
# Env as rows1700.sh (T1700_SEEDS, T1700_CPUS, T1700_PY, T1700_FFMPEG, ROWS1700_HOLD).
[ $# -ge 3 ] || { sed -n '2,7p' "$0"; exit 2; }
L=$1; shift
ROWS1700_LANE=$L exec bash "$(cd "$(dirname "$0")" && pwd)/rows1700.sh" "$@"
