#!/bin/bash
# Task 1669: the picture rows of a pair IN PLACE on the lane host that rendered the clips, so the frames never cross
# the tunnel. A thin front of rows1669.sh (its head has the rules: the lane's exclusive lock, 540 s a hold, exit 7 =
# run the same command again, exit 75 = ttp occupancy says stay off).
#   rowslane1669.sh <yyz2-c21u08|yyz2-d30u08> <ARM label> <BASE label> <case>
#   rowslane1669.sh <lane> --stop <ARM label> <BASE label>
# Env as rows1669.sh (T1669_SEEDS, T1669_CPUS, T1669_PY, T1669_FFMPEG, ROWS1669_HOLD).
[ $# -ge 3 ] || { sed -n '2,7p' "$0"; exit 2; }
L=$1; shift
ROWS1669_LANE=$L exec bash "$(cd "$(dirname "$0")" && pwd)/rows1669.sh" "$@"
