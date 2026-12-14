#!/bin/bash
# read1853.sh: read-only state of FastH3's CPU renders on the four Beanfield boxes, for task 1853's second note to Quad.
# One ssh a box, BatchMode, 12 s connect timeout, no retry. It signals nothing and writes nothing on a box.
# Box clocks are UTC: PST = UTC - 8 h.
P='ps -o pid,lstart,etimes,args -u $(id -un) | grep -E "ref1841|ref1517|ref1770|queue.*1792|mid1792|chain1841|jobfold1825" | grep -v grep | cut -c1-230'
F='--time-style=+%m-%d_%H:%M:%S'
one() { echo "######## $1"; timeout 40 ssh -o BatchMode=yes -o ConnectTimeout=12 "$1" "date -u +now_%H:%M:%S; uptime -s; $P; $2" 2>&1 | cut -c1-240; echo "rc=$?"; }
one yyz2-d35u02 "ls -l $F /mnt/raid/smarton/fasth3-t1825fold/out/ 2>&1 | grep -E 'forward|DONE|mp4' ; ls -l $F /mnt/raid/smarton/fasth3-t1792/ref-fl-s42-f4/ 2>&1 | grep -E 'forward|DONE|mp4'; tail -n 3 /mnt/raid/smarton/fasth3-t1792/detach/queue.log"
one yyz2-c21u08 "U=/mnt/raid/smarton/fasth3-t1792; tail -n 5 \$U/detach/queue.log; ls \$U/defer 2>&1; for d in \$U/ref-text-s42-f4-bf16 \$U/ref-fl-s42-f6; do echo \$d; ls -l $F \$d 2>&1 | grep -E 'forward|DONE|mp4'; tail -n 2 \$d/run.log 2>/dev/null; done"
one yyz2-d30u08 "T=/mnt/raid/smarton/fasth3-t1841; cat \$T/chain-b.rc \$T/chain-a.rc 2>&1; tail -n 4 \$T/detach/chain1841.log; for d in \$T/ref-voice768-s42 \$T/ref-voice-s42; do echo \$d; ls -l $F \$d 2>&1 | grep -E 'forward|DONE|mp4'; grep -E 'forward [0-9]+: [0-9.]+ min' \$d/run.log 2>/dev/null | cut -c1-60; tail -n 2 \$d/run.log 2>/dev/null; done; ls /mnt/raid/smarton/fasth3-t1843/ | tr '\n' ' '; echo; U=/mnt/raid/smarton/fasth3-t1792; ls -d \$U 2>&1; ls -l $F \$U/ref-fl-s42-f6 2>&1 | grep -E 'forward|DONE|mp4'; tail -n 2 \$U/ref-fl-s42-f6/run.log 2>/dev/null"
# yyz2-c31u02 is left out: Quad holds it (two reboots and a crash on purpose) until its free note; no ssh there.
