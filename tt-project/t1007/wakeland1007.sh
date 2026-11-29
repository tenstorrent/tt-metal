#!/bin/bash
# wakeland1007.sh: t1007's wait before its first landing (reference jobs at 4 steps, head 33aea7fe442). Read-only,
# seconds. Exit 0 once both are in: the verdict steps of the reference 4-step labels (wakeq1007.sh r4) and the
# default-path job of the landing head (chain d, detached in run 3628); also at once when either side failed.
# Else one line and exit 1.
G=/home/smarton/fasth3/tt-metal; T=$G/tt-project/t1007; RC=$G/tt-project/state/runs/3628/chain1007d.rc
a=$(bash $T/wakeq1007.sh r4); ra=$?
if [ -e $RC ] || $G/tt-project/harness/bin/ttp detach --check $RC > /dev/null 2>&1; then
  rb=0; b="default-path chain ended $(cat $RC 2> /dev/null || echo 'with no rc')"
else
  rb=1; b="default-path chain runs: $(tail -1 $T/chain1007d.log 2> /dev/null | cut -c1-110)"
fi
[ $rb != 0 ] || [ "$(cat $RC 2> /dev/null)" = 0 ] || { echo "t1007: $b"; exit 0; }
if [ $ra = 0 ]; then case "$a" in *"verdict steps of"*) ;; *) echo "$a"; exit 0 ;; esac; fi
[ $ra != 0 ] || [ $rb != 0 ] || { echo "$a; $b"; exit 0; }
echo "$a; $b"; exit 1
