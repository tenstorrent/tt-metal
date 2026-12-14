#!/bin/bash
# t1831: a broker job that opens nothing, to read what the broker puts in a job's env (mask, env file) and its id format
echo "TTH=${TT_METAL_HOME-unset} MASK=${TT_VISIBLE_DEVICES-unset} chips=$(ls /dev/tenstorrent 2> /dev/null | grep -c '^[0-9]') cpus=$(nproc) user=$(id -un) cwd=$PWD"
