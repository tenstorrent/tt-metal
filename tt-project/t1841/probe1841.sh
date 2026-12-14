#!/bin/bash
# probe1841.sh dump | b1 | a N: wake probe of task 1841 (read-only, one ssh). Exit 0 once the wait is over, 1 while not.
#   dump: the broker job of devjob.id is no longer queued or running.
#   b1:   arm B (voice768) has forward 1 saved or has ended, or the chain job has ended.
#   a N:  arm A (voice) has N rows in rows-voice.txt (7 = 6 forwards and DONE) or has ended, or the chain job has ended.
R=/mnt/raid/smarton/fasth3-t1841; D=$(cd "$(dirname "$0")" && pwd); ID=$(cat $D/devjob.id 2> /dev/null)
out=$(timeout 40 ssh -o BatchMode=yes -o ConnectTimeout=12 yyz2-d30u08 "echo status=\$(tt-device-mcp status -j ${ID:-none} 2>&1 | grep -m1 -i '^Status' | tr -s ' '); echo b=\$(grep -c '^forward' $R/rows-voice768.txt 2> /dev/null); echo a=\$(grep -c -e '^forward' -e '^DONE' $R/rows-voice.txt 2> /dev/null); echo brc=\$(cat $R/chain-b.rc 2> /dev/null); echo arc=\$(cat $R/chain-a.rc 2> /dev/null); echo rc=\$(cat $R/detach/chain1841.rc 2> /dev/null)" 2> /dev/null) ||
  { echo "t1841: no answer from yyz2-d30u08"; exit 1; }
val() { echo "$out" | sed -n "s/^$1=//p" | head -n 1; }
case ${1:-dump} in
dump) val status | grep -qiE 'queued|running' && { echo "t1841: the dump job waits or runs at the broker"; exit 1; }
  val status | grep -qi status || { echo "t1841: no status line from the broker"; exit 1; }
  echo "t1841: the dump job ended ($(val status))"; exit 0 ;;
b1) [ -n "$(val rc)" ] && { echo "t1841: the chain job ended rc=$(val rc)"; exit 0; }
  [ -n "$(val brc)" ] && { echo "t1841: arm B ended rc=$(val brc), $(val b) forwards saved"; exit 0; }
  [ "$(val b)" -ge 1 ] 2> /dev/null && { echo "t1841: arm B has forward 1"; exit 0; }
  echo "t1841: arm B has not saved forward 1"; exit 1 ;;
a) [ -n "$(val rc)" ] && { echo "t1841: the chain job ended rc=$(val rc), arm A rows $(val a)"; exit 0; }
  [ -n "$(val arc)" ] && { echo "t1841: arm A ended rc=$(val arc), rows $(val a)"; exit 0; }
  [ "$(val a)" -ge "${2:-1}" ] 2> /dev/null && { echo "t1841: arm A has $(val a) rows"; exit 0; }
  echo "t1841: arm A has not reached row ${2:-1}"; exit 1 ;;
esac
exit 2
