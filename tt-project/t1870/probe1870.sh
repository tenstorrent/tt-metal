#!/bin/bash
# task 1870: the wait probe for the matched forward on yyz2-d26u08 (read-only on the box; one small state file here).
# exit 0: the run ended, or it is gone (the host restarted, the process died), or the box has not answered for 20 min:
#         the wake then pulls the rows (pullmatch1870.sh) or restarts the forward on another box.
# exit 1: it still runs, or the box has not answered for under 20 min.
set -u
BOX=yyz2-d26u08; T=/home/smarton/fasth3-t1870; PID=${PID1870:-2991730}
S=/home/smarton/fasth3/data/flash-fl-voice-cpu-ref/match-R/probe-noanswer-since
W="match1870: waits on the matched CPU forward on yyz2-d26u08"
out=$(timeout 40 ssh -o BatchMode=yes -o ConnectTimeout=12 $BOX "ls $T/detach/match1870.rc 2>/dev/null; ps -o args= -p $PID 2>/dev/null | grep -c ref1870.py | sed 's/^/alive=/'; echo answered" 2>/dev/null)
now=$(date +%s)
case "$out" in
  *answered*) rm -f $S ;;
  *) [ -f $S ] || echo $now > $S
     if [ $((now - $(cat $S))) -ge 1200 ]; then echo "match1870: yyz2-d26u08 has not answered for 20 min"; exit 0; fi
     echo "$W"; exit 1 ;;
esac
case "$out" in *match1870.rc*) echo "match1870: ended"; exit 0 ;; esac
case "$out" in *alive=1*) echo "$W"; exit 1 ;; esac
echo "match1870: the process is gone"; exit 0
