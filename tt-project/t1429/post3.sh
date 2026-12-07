#!/bin/bash
# t1429: the CPU post step of wave 3, started only after the post step of wave 2 (detached job post2 of run 5196)
# has ended, so two post steps never write the table at once. Usage: post3.sh <rc file to wait for> <chain>...
set -u
RC=${1:?rc file}; shift
while [ ! -e "$RC" ]; do sleep 60; done
exec bash /home/smarton/fasth3/tt-metal/tt-project/t1429/after1429.sh "$@"
