#!/bin/bash
# FastH3 task 1486, blx04 side: copy the box-side scripts, main 87a83b29395d's built-files bundle, the sfpi file
# list and the author arm's inputs to yyz2-d35u08 under /mnt/raid/smarton/fasth3-dev1452, start setup1486.sh there
# and read how far it is. Host CPU only on both sides: nothing here opens a device.
#   stage1486.sh ship       make the folders, print the box's listings, rsync the files (a rerun sends what changed)
#   stage1486.sh setup      start `setup1486.sh all` detached on the box, unless it is done or running
#   stage1486.sh status     DONE-m* files and the last 3 log lines; exit 0 done, 3 failed and stopped, 1 otherwise
#   stage1486.sh log [N]    the last N (25) lines of the box's setup.log and the telemetry proof
# Every ssh and rsync goes under `ttp lock --shared`, with a time limit, and is started only when it will have
# ended before the next minute of the hour that ends in 7 (no ssh in minutes ending 7, 8 or 9).
set -uo pipefail
R=/home/smarton/fasth3/tt-metal; P=$R/tt-project; E=$P/t1486
A=yyz2-d35u08; T=/mnt/raid/smarton/fasth3-dev1452
X=/home/smarton/fasth3/data/t1452/stage; Y=/home/smarton/fasth3/data/t1473
BUNDLE_SHA=5ba70a1747234b2097bb98be81acc8e8719907a270d694be63c6c615c51d78fb
cd $R || exit 1
# wait while the minute ends in 7, 8 or 9, or a call of $1 seconds would run into such a minute
gap() {
  local m s
  while m=$(date +%M); s=$(date +%S); case $m in ?7|?8|?9) true ;; *) [ $(( (10#$m % 10) * 60 + 10#$s + $1 )) -gt 418 ] ;; esac; do sleep 15; done
}
box() {  # box SECONDS 'command for the box'
  gap $1
  tt-project/harness/bin/ttp lock --shared $A -- timeout $1 tt-project/harness/bin/ssh -o BatchMode=yes -o ConnectTimeout=15 $A "$2" < /dev/null
}
put() {  # put MOST-SECONDS SOURCE... DEST-ON-THE-BOX (the limit is cut to what is left before the minute ending in 7)
  local n=$1 left; shift
  gap 20
  left=$(( 418 - (10#$(date +%M) % 10) * 60 - 10#$(date +%S) )); [ $left -lt $n ] && n=$left
  tt-project/harness/bin/ttp lock --shared $A -- timeout $n rsync -a --partial \
    -e "$P/harness/bin/ssh -o BatchMode=yes -o ConnectTimeout=15" "${@:1:$#-1}" "$A:${!#}" < /dev/null
}
HEAD='T=/mnt/raid/smarton/fasth3-dev1452; K=$T/tasks/t1486; cd $T || exit 9; '
case ${1:?ship, setup, status or log} in
ship)
  echo "$BUNDLE_SHA  $X/ship/bundle.tar.xz" | sha256sum -c --quiet || { echo "the bundle is not main 87a83b29395d's"; exit 1; }
  box 40 "$HEAD"'mkdir -p $K $T/ship1486 $T/in1486 || exit 8
    echo "LANE $(ls $T | tr "\n" " ")"
    echo "CACHE"; ls $T/cache/dit/minimax-h3/*/ 2>&1 | head -40
    echo "FLASH"; ls $T/models/flash $T/models/flash/fl2va_bf16 2>&1 | head -20' || { echo "ship: the first ssh call failed"; exit 1; }
  put 60 $E/*.sh $E/*.py $T/tasks/t1486/ || { echo "ship: scripts not sent"; exit 1; }
  put 60 $Y/assets $Y/cases.json $T/in1486/ || { echo "ship: inputs not sent"; exit 1; }
  put 280 $X/ship/bundle.tar.xz $X/in/SHA256SUMS.sfpi $T/ship1486/ || { echo "ship: bundle not sent yet (rerun goes on)"; exit 1; }
  echo "ship: sent" ;;
setup)
  box 30 "$HEAD"'[ -e DONE-mcheck ] && { echo "setup: DONE-mcheck is there"; exit 0; }
    p=$(cat $K/setup.pid 2> /dev/null)
    [ -n "$p" ] && grep -qa setup1486 /proc/$p/cmdline 2> /dev/null && { echo "setup: runs already, pid $p"; exit 0; }
    [ -s $K/setup1486.sh ] && [ -s $T/ship1486/bundle.tar.xz ] || { echo "setup: ship first"; exit 7; }
    setsid nohup bash $T/tasks/t1486/setup1486.sh all > $T/tasks/t1486/setup.log 2>&1 < /dev/null & echo $! > $T/tasks/t1486/setup.pid
    echo "setup: started, pid $(cat $K/setup.pid)"' ;;
status)
  out=$(box 30 "$HEAD"'echo "done: $(ls DONE-m* 2> /dev/null | tr "\n" " ")"
    tail -n 3 $K/setup.log 2> /dev/null | cut -c1-300
    p=$(cat $K/setup.pid 2> /dev/null); alive=0
    [ -n "$p" ] && grep -qa setup1486 /proc/$p/cmdline 2> /dev/null && alive=1
    if [ -e DONE-mcheck ]; then echo "STATE1486 done"
    elif [ $alive = 0 ] && grep -q SETUP1486_FAIL $K/setup.log 2> /dev/null; then echo "STATE1486 failed"
    else echo "STATE1486 open, setup alive $alive"; fi')
  rc=$?; echo "$out"
  case $out in *"STATE1486 done"*) exit 0 ;; *"STATE1486 failed"*) exit 3 ;; esac
  [ $rc = 0 ] || echo "status: ssh rc $rc"
  exit 1 ;;
log)
  box 30 "$HEAD""tail -n ${2:-25} "'$K/setup.log 2> /dev/null | cut -c1-300; echo "PROOF"; cut -c1-300 $K/telem-proof.txt 2> /dev/null | tail -n 12' ;;
*) echo "ship, setup, status or log"; exit 2 ;;
esac
