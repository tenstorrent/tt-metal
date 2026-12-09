#!/bin/bash
# t1657: the job with the serving callbacks (arms K, S7, S9, T7 of drive_t1657.py): run1657.sh with its rows in out2/.
T1657_OUT=/home/smarton/fasth3/data/t1657/out2 exec bash "$(dirname "$0")/run1657.sh" "$@"
