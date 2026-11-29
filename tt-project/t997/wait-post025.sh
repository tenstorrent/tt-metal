#!/bin/bash
# retry_when probe for the Mystic Turbo 0.25 rows (rerun025.sh m renders, post025.sh scores):
#   wait-post025.sh <rc file of the m watcher> <rc file of post025> [<marker file>]
# Exit 0 (wake) when the m watcher ended with another exit than 0 (a wake must handle it at once), when the marker
# file is there and not empty (post025's stage1.done), or when post025 has ended, whatever its exit.
# Exit 1 while none of these holds. A job that was never recorded (ttp detach --check exit 2) is passed on, so the
# wake sees a broken probe. Read-only.
T=/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp
m=${1:?rc file of the m watcher}; p=${2:?rc file of post025}; k=${3:-}
out=$($T detach --check "$m" 2>&1); rc=$?
echo "t997 0.25 Turbo rows, render watcher: $out"
case $rc in 0 | 1) ;; 4) exit 0 ;; *) exit $rc ;; esac
if [ -n "$k" ] && [ -s "$k" ]; then echo "t997 0.25 Turbo rows, marker $k: $(cat "$k")"; exit 0; fi
out=$($T detach --check "$p" 2>&1); rc=$?
echo "t997 0.25 Turbo rows, post steps: $out"
case $rc in 0 | 4) exit 0 ;; *) exit $rc ;; esac
