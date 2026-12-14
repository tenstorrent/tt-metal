#!/bin/bash
# probe1841.sh dump | b1 | a N | next N: wake probe of task 1841 (read-only, one ssh). Exit 0 once the wait is over, 1 while not.
#   dump: the broker job of devjob.id is no longer queued or running.
#   b1:   arm B (voice768) has forward 1 saved or has ended, or the chain job has ended.
#   a N:  arm A (voice) has N rows in rows-voice.txt (7 = 6 forwards and DONE) or has ended, or the chain job has ended.
R=/mnt/raid/smarton/fasth3-t1841; D=$(cd "$(dirname "$0")" && pwd); ID=$(cat $D/devjob.id 2> /dev/null)
out=$(timeout 40 ssh -o BatchMode=yes -o ConnectTimeout=12 yyz2-d30u08 "echo status=\$(tt-device-mcp status -j ${ID:-none} 2>&1 | grep -m1 -i '^Status' | tr -s ' '); echo b=\$(grep -c '^forward' $R/rows-voice768.txt 2> /dev/null); echo a=\$(grep -c -e '^forward' -e '^DONE' $R/rows-voice.txt 2> /dev/null); echo brc=\$(cat $R/chain-b.rc 2> /dev/null); echo arc=\$(cat $R/chain-a.rc 2> /dev/null); echo rc=\$(cat $R/detach/chain1841.rc 2> /dev/null); echo boot=\$(cat /proc/sys/kernel/random/boot_id); echo boot0=\$(cat $R/detach/chain1841.boot 2> /dev/null); kill -0 \$(cat $R/detach/chain1841.pid 2> /dev/null) 2> /dev/null && echo alive=1 || echo alive=0" 2> /dev/null) ||
  { case ${1:-} in next | c) out= ;; *) echo "t1841: no answer from yyz2-d30u08"; exit 1 ;; esac; }
val() { echo "$out" | sed -n "s/^$1=//p" | head -n 1; }
# the chain is gone with no result (a reboot of the box, or its process died): the wait is over, restart it (NOTES.md)
gone() { [ -z "$(val rc)" ] || return 1
  [ -n "$(val boot0)" ] && [ "$(val boot)" != "$(val boot0)" ] && { echo "t1841: yyz2-d30u08 rebooted since the chain started: restart the chain"; return 0; }
  [ "$(val alive)" = 0 ] && { echo "t1841: the chain's process is gone with no result: restart the chain"; return 0; }
  return 1; }
# next N: the first of: arm A on yyz2-d26u08 (job upd1841 in /home/smarton/fasth3-t1841, since 00:26 PST 12-14; its
# fall-back is job upc1841 on yyz2-c21u08: AB=yyz2-c21u08 AJ=upc1841 RA=$R reads that one) has N rows or its job has
# ended or died; arm B on yyz2-d30u08 has forward 1 or has ended. Two ssh calls; a box with no answer counts as not yet.
# c N: arm A alone (one more ssh beside the one above).
# next 99: arm B's forward 1, or a failure of arm A's job or of its stage copy (arm A's own rows do not end the wait).
if [ "${1:-}" = next ] || [ "${1:-}" = c ]; then
  AB=${AB:-yyz2-d26u08}; AJ=${AJ:-upd1841}; RA=${RA:-/home/smarton/fasth3-t1841}
  # the stage copy to yyz2-d26u08 (job copy1841d of run 7264): a failed one ends the wait (start it again, NOTES.md)
  CR=$D/../state/runs/7264/copy1841d.rc
  [ "$AB" = yyz2-d26u08 ] && [ -s $CR ] && [ "$(cat $CR)" != 0 ] && { echo "t1841: the stage copy to yyz2-d26u08 ended rc=$(cat $CR): start it again"; exit 0; }
  o35=$(timeout 40 ssh -o BatchMode=yes -o ConnectTimeout=12 $AB "echo a=\$(grep -c -e '^forward' -e '^DONE' $RA/rows-voice.txt 2> /dev/null); echo uprc=\$(cat $RA/detach/$AJ.rc 2> /dev/null); kill -0 \$(cat $RA/detach/$AJ.pid 2> /dev/null) 2> /dev/null && echo up=1 || echo up=0" 2> /dev/null) || o35=
  v35() { echo "$o35" | sed -n "s/^$1=//p" | head -n 1; }
  [ -n "$(v35 uprc)" ] && { echo "t1841: the arm A job on $AB ended rc=$(v35 uprc), rows $(v35 a)"; exit 0; }
  [ "$(v35 up)" = 0 ] && { echo "t1841: the arm A job on $AB is gone with no result (a reboot?): restart it"; exit 0; }
  [ "$(v35 a)" -ge "${2:-1}" ] 2> /dev/null && { echo "t1841: arm A has $(v35 a) rows"; exit 0; }
  [ "$1" = c ] && { echo "t1841: arm A has not reached row ${2:-1}"; exit 1; }
  gone && exit 0
  [ -n "$(val brc)" ] && { echo "t1841: arm B ended rc=$(val brc), $(val b) forwards saved"; exit 0; }
  [ "$(val b)" -ge 1 ] 2> /dev/null && { echo "t1841: arm B has forward 1"; exit 0; }
  echo "t1841: neither arm has reached its next row"; exit 1
fi
case ${1:-dump} in
dump) val status | grep -qiE 'queued|running' && { echo "t1841: the dump job waits or runs at the broker"; exit 1; }
  val status | grep -qi status || { echo "t1841: no status line from the broker"; exit 1; }
  echo "t1841: the dump job ended ($(val status))"; exit 0 ;;
b1) gone && exit 0
  [ -n "$(val rc)" ] && { echo "t1841: the chain job ended rc=$(val rc)"; exit 0; }
  [ -n "$(val brc)" ] && { echo "t1841: arm B ended rc=$(val brc), $(val b) forwards saved"; exit 0; }
  [ "$(val b)" -ge 1 ] 2> /dev/null && { echo "t1841: arm B has forward 1"; exit 0; }
  echo "t1841: arm B has not saved forward 1"; exit 1 ;;
a) gone && exit 0
  [ -n "$(val rc)" ] && { echo "t1841: the chain job ended rc=$(val rc), arm A rows $(val a)"; exit 0; }
  [ -n "$(val arc)" ] && { echo "t1841: arm A ended rc=$(val arc), rows $(val a)"; exit 0; }
  [ "$(val a)" -ge "${2:-1}" ] 2> /dev/null && { echo "t1841: arm A has $(val a) rows"; exit 0; }
  echo "t1841: arm A has not reached row ${2:-1}"; exit 1 ;;
esac
exit 2
