#!/usr/bin/env bash
# Task 1438: one progress line for obligation o569 once the start chain (bean/go1438.sh) has started the render on a
# box. It reads the chain's state file and ends with the chain.   prog1438.sh RUN_DIR
set -uo pipefail
R=/home/smarton/fasth3/tt-metal; TTP=$R/tt-project/harness/bin/ttp; D=/home/smarton/fasth3/data/t1438
RUN=${1:?the run folder that holds go1438b.rc}
until grep -q "^started=" "$D/go.state" 2> /dev/null; do
  [ -s "$RUN/go1438b.rc" ] && { echo "the chain ended before a start"; exit 0; }
  sleep 120
done
b=$(grep "^box=" "$D/go.state" | tail -n 1 | cut -d= -f2-)
"$TTP" obligation progress o569 "task 1438: the float32 reference render (LightX2V first+last, seed 44, 175 frames, 1344x768) was started on $b ($(grep "^started=" "$D/go.state" | tail -n 1 | cut -d= -f2-)); start log $D/start-$b.log, machine change record $D/change-$b.txt" --task 1438
