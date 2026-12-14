#!/bin/bash
# FastH3 task 1843, wake probe of run 7270's hand-off (read-only, one ssh). Exit 0: the forward-2 fp32 table is there
# and broker job 074 (dev-b0feed) has ended, or the bf16 control has ended, or the backstop time is past. Exit 1: not yet.
Q=/mnt/raid/smarton/fasth3-t1843; WAIT="t1843: waits for the forward-2 fp32 table and broker job 074"
out=$(timeout 40 ssh -o BatchMode=yes -o ConnectTimeout=12 yyz2-d30u08 "test -e $Q/cmp/OK-f2afp32 && echo F2; test -s $Q/dev-b0feed/job.rc && echo RC; tt-device-mcp status 2>/dev/null | grep -qE '^ +([0-9]+ +)?074 ' && echo INQ; test -e $Q/cmp/OK-refend && echo END; echo ALIVE" 2>/dev/null)
case "$out" in *ALIVE*) ;; *) echo "$WAIT"; exit 1;; esac
now=$(date +%s); BACK=${T1843_BACKSTOP:-1797242400}   # 02:00 PST 12-14
case "$out" in *END*) echo "t1843: the bf16 control ended"; exit 0;; esac
if echo "$out" | grep -q F2; then
  if echo "$out" | grep -q RC || ! echo "$out" | grep -q INQ; then echo "t1843: forward-2 table and job 074 are in"; exit 0; fi
fi
[ "$now" -ge "$BACK" ] && { echo "t1843: backstop time reached"; exit 0; }
echo "$WAIT"; exit 1
