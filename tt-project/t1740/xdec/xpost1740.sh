#!/bin/bash
# xpost1740.sh: detached driver of the project host. Waits (one short read every 2 minutes, under the CPU lock, each
# ssh with its own timeout) until the cross-decode on yyz2-c31u02 has ended, then runs xread1740.sh (fetch, sha256
# check, the one encode of both decodes, lines B1, A and B2) until it is done. Log: read/POST.txt; end marker with the
# exit code: read/POST.rc (0 done, 3 decode not done after 75 reads, 4 decode failed, else xread1740.sh's code).
# It never writes on the box and never restarts the decode.
cd /home/smarton/fasth3/tt-metal || exit 1
H=yyz2-c31u02; X=/mnt/raid/smarton/fasth3-t1740/xdec; D=/home/smarton/fasth3/data/t1740/xdec/read; P=$D/POST.txt
mkdir -p $D; rm -f $D/POST.rc
say() { echo "[xpost1740 $(TZ=America/Los_Angeles date +%H:%M:%S) PST] $*" >> $P; echo "$*"; }
fin() { say "$2"; ttp progress report "$3" --key t1740-xdec "$2" > /dev/null 2>&1; echo "$1" > $D/POST.rc.tmp && mv $D/POST.rc.tmp $D/POST.rc; exit "$1"; }
st=; last=
for i in $(seq 1 75); do
  out=$(ttp lock --cpu $H -- timeout 60 ssh -o BatchMode=yes -o ConnectTimeout=12 $H "cat $X/state; tail -n 1 $X/out/xdec.log | cut -c1-160" 2> /dev/null)
  st=$(echo "$out" | sed -n 1p | cut -c1-120); l=$(echo "$out" | sed -n 2p)
  [ -n "$l" ] && [ "$l" != "$last" ] && { last=$l; say "box: $l"; }
  case "$st" in
    done) break ;;
    running | "") ;;
    *) fin 4 "decode state on the box: $st" failure ;;
  esac
  sleep 120
done
[ "$st" = done ] || fin 3 "decode not done after 75 reads (last state '$st')" failure
say "decode done on the box"
rc=75
for j in 1 2 3 4 5 6 7 8 9 10; do
  tt-project/t1740/xdec/xread1740.sh >> $P 2>&1; rc=$?
  [ $rc = 75 ] || break
  sleep 15
done
[ $rc = 0 ] && fin 0 "xread1740.sh done: b1.txt and first.txt written" result
fin $rc "xread1740.sh ended with $rc: $(tail -n 1 $P | cut -c1-200)" failure
