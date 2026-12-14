#!/bin/bash
# probe1841.sh dump | f N: wake probe of task 1841 (read-only, one ssh). Exit 0 once the wait is over, 1 while not.
#   dump: the broker job of devjob.id is no longer queued or running.
#   f N:  rows-voice.txt has N saved forwards (7 = the DONE line too), or the render job has ended.
R=/mnt/raid/smarton/fasth3-t1841; D=$(cd "$(dirname "$0")" && pwd); ID=$(cat $D/devjob.id 2> /dev/null)
out=$(timeout 40 ssh -o BatchMode=yes -o ConnectTimeout=12 yyz2-d30u08 "echo status=\$(tt-device-mcp status -j ${ID:-none} 2>&1 | grep -m1 -i '^Status' | tr -s ' '); echo forwards=\$(grep -c '^forward' $R/rows-voice.txt 2> /dev/null); echo done=\$(grep -c '^DONE' $R/rows-voice.txt 2> /dev/null); echo rc=\$(cat $R/detach/render1841.rc 2> /dev/null)") ||
  { echo "t1841: no answer from yyz2-d30u08"; exit 1; }
val() { echo "$out" | sed -n "s/^$1=//p" | head -n 1; }
case ${1:-dump} in
dump) val status | grep -qiE 'queued|running' && { echo "t1841: the dump job waits or runs at the broker"; exit 1; }
  val status | grep -qi status || { echo "t1841: no status line from the broker"; exit 1; }
  echo "t1841: the dump job ended ($(val status))"; exit 0 ;;
f) a=$(val forwards); b=$(val done); n=$(( ${a:-0} + ${b:-0} )); [ -n "$(val rc)" ] && { echo "t1841: the render job ended rc=$(val rc), $n rows"; exit 0; }
  [ "$n" -ge "${2:-1}" ] && { echo "t1841: $n rows"; exit 0; }
  echo "t1841: the render has not reached row ${2:-1}"; exit 1 ;;
esac
exit 2
