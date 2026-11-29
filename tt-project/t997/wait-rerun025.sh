#!/bin/bash
# retry_when probe for the two 0.25 re-run watchers (rerun025.sh m and f):
#   wait-rerun025.sh <rc file of the m watcher> <rc file of the f watcher>
# Exit 0 once either watcher has ended (whatever its rc), 1 while both run; another exit of
# `ttp detach --check` (a watcher that died without its rc file) is passed on, so the wake sees it as broken.
T=/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp; w=1
for f in "$@"; do
  out=$($T detach --check "$f" 2>&1); rc=$?
  echo "t997 0.25 re-run: $out"
  case $rc in 0) exit 0 ;; 1) ;; *) w=$rc ;; esac
done
exit $w
