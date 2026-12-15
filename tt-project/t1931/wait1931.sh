#!/bin/bash
# t1931: the wait of the hand-off (read-only, no ssh): 0 once the files of broker job 494 are whole on the
# project host (fetch-two/DONE) or the watcher has ended without them; 1 while the watcher still tries.
R=/home/smarton/fasth3/tt-metal; F=$R/tt-project/t1931/fetch-two
RC=${WATCH1931_RC:-$(cat "$R/tt-project/t1931/watch.rcpath" 2>/dev/null)}
if [ -e "$F/DONE" ]; then echo "t1931: the files of broker job 494 are on the project host"; exit 0; fi
"$R/tt-project/harness/bin/ttp" detach --check "$RC" > /dev/null 2>&1; c=$?
if [ $c = 1 ]; then echo "t1931 waits for a route window to yyz2-d30u08: the watcher copies the files of broker job 494"; exit 1; fi
echo "t1931: the watcher ended without the files (check code $c): start it again"; exit 0
