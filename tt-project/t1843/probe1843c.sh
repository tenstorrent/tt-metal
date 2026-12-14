#!/bin/bash
# FastH3 task 1843, wake probe of run 7289's hand-off (read-only, one ssh). Exit 0: the authors' bf16 control has ended and
# watcher a has written its end table (cmp/OK-refend), or the backstop time is past. Exit 1: not yet. A render that the
# re-timing task has paused (state T) is still waiting: the probe looks only at the marker, never at the process.
Q=/mnt/raid/smarton/fasth3-t1843; WAIT="t1843: waits for the authors' bf16 control (cmp/OK-refend)"
out=$(timeout 40 ssh -o BatchMode=yes -o ConnectTimeout=12 yyz2-d30u08 "test -e $Q/cmp/OK-refend && echo END; echo ALIVE" 2>/dev/null)
case "$out" in *ALIVE*) ;; *) echo "$WAIT"; exit 1;; esac
case "$out" in *END*) echo "t1843: the bf16 control ended"; exit 0;; esac
now=$(date +%s); BACK=${T1843_BACKSTOP:-1797251400}   # 04:30 PST 12-14
[ "$now" -ge "$BACK" ] && { echo "t1843: backstop time reached"; exit 0; }
echo "$WAIT"; exit 1
