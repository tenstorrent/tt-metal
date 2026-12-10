#!/bin/bash
# onpass1677.sh: run once the chain has ended (the wait's on_pass_cmd): the pairs of seeds 52 and 51. Always exits 0.
W=/home/smarton/fasth3/data/t1677/post/pairs
mkdir -p "$W" || exit 0
/home/smarton/fasth3/tt-metal/tt-project/t1677/pairs1677.sh 52 51 > "$W/pairs.log" 2>&1
exit 0
