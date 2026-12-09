#!/bin/bash
# gohf1659.sh <rc file of the bf16 chain>: one render per host, the bf16 forward first. Waits for the end of the bf16
# chain (fetched, failed, deadline, or its detach rc file), then runs task 1659's HyperFlow chain go1659.sh as it is,
# with the disk floor that fits a box that holds its weights already (the default 260 GB is for the first start, when
# 130 GB of weights are still to fetch: with 177 GB free the chain of run 6325 could never start the render again).
set -u
R=/home/smarton/fasth3/tt-metal; D=/home/smarton/fasth3/data/t1659; MB=$D/bf16-started; RC1=${1:?the rc file of the bf16 chain}
while [ ! -e "$MB/fetched" ] && [ ! -e "$MB/FAILED" ] && [ ! -e "$MB/DEADLINE" ] && [ ! -e "$RC1" ]; do sleep 60; done
echo "[$(date -u +%FT%TZ)] gohf1659: the bf16 chain ended ($(ls "$MB" | tr '\n' ' ')); the HyperFlow chain starts with DISK_GB=20" >> "$D/go1659.log"
rm -f "$D/go1659.host-deadline" "$D/go1659.render-deadline" "$D"/go1659.free.*
cd "$R" && exec env YIELD_TOLD=1 LOOK_GAP_S=600 DISK_GB=20 HOST_WAIT_S=172800 bash tt-project/t1659/bean/go1659.sh
