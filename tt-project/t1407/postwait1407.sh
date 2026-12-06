#!/bin/bash
# Task 1407: wait for the end of chain mys (mys.done, or the chain's process gone), then run the post step once.
# The post step stays off the CPU while the device jobs render, so their seconds rows are not loaded by it.
T=/home/smarton/fasth3/tt-metal/tt-project/t1407
pid=$(cat "$T/mys.pid" 2>/dev/null)
while [ ! -e "$T/mys.done" ]; do
    [ -n "$pid" ] && [ ! -d "/proc/$pid" ] && { sleep 20; [ -e "$T/mys.done" ] || echo "postwait1407: chain process $pid is gone with no mys.done; post step on what landed"; break; }
    sleep 30
done
echo "postwait1407: chain rc $(cat "$T/mys.done" 2>/dev/null || echo none) at $(TZ=America/Los_Angeles date +%H:%M) PST"
exec bash "$T/post1407.sh"
