#!/bin/bash
# post1740.sh: detached driver of the project host. Waits (one short read every 2 minutes, under the CPU lock, each
# ssh with its own timeout) until the LightX2V 107-frame reference on yyz2-c31u02 has ended, then runs lx107.sh
# (fetch, sha256 check, the one encode, lines B1, A and B2) until it is done. Log: lx107/POST.txt; end marker with
# the exit code: lx107/POST.rc (0 done, 3 render not done after 75 reads, 4 render failed, else lx107.sh's code).
# It never writes on the box and never restarts the render.
cd /home/smarton/fasth3/tt-metal || exit 1
H=yyz2-c31u02; R=/mnt/raid/smarton/fasth3-t1740; D=/home/smarton/fasth3/data/t1740/lx107; P=$D/POST.txt
mkdir -p $D; rm -f $D/POST.rc
say() { echo "[post1740 $(TZ=America/Los_Angeles date +%H:%M:%S) PST] $*" >> $P; echo "$*"; }
fin() { say "$2"; ttp progress report "$3" --key t1740-lx107 "$2" > /dev/null 2>&1; echo "$1" > $D/POST.rc.tmp && mv $D/POST.rc.tmp $D/POST.rc; exit "$1"; }
fwd=0; st=
for i in $(seq 1 75); do
  out=$(ttp lock --cpu $H -- timeout 60 ssh -o BatchMode=yes -o ConnectTimeout=12 $H "cat $R/state; grep -c '\"forward\"' $R/out/progress.jsonl" 2> /dev/null)
  st=$(echo "$out" | sed -n 1p | cut -c1-120); n=$(echo "$out" | sed -n 2p)
  case "$n" in [0-9]*) [ "$n" != "$fwd" ] && { fwd=$n; say "forwards saved on the box: $n of 4"; } ;; esac
  case "$st" in
    done) break ;;
    running | "") ;;
    *) fin 4 "render state on the box: $st" failure ;;
  esac
  sleep 120
done
[ "$st" = done ] || fin 3 "render not done after 75 reads (last state '$st', forwards $fwd)" failure
say "render done on the box"
rc=75
for j in 1 2 3 4 5 6 7 8 9 10; do
  tt-project/t1740/lx107.sh >> $P 2>&1; rc=$?
  [ $rc = 75 ] || break
  sleep 15
done
[ $rc = 0 ] && fin 0 "lx107.sh done: b1.txt and first.txt written" result
fin $rc "lx107.sh ended with $rc: $(tail -n 1 $P | cut -c1-200)" failure
