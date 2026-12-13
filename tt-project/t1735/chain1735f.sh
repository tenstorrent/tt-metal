#!/bin/bash
# t1735: the text-only ErosMax clip that gives the female scene's start picture (own model, own prompt), on yyz2-d35u02.
P=/home/smarton/fasth3/tt-metal/tt-project; D=/home/smarton/fasth3/data/t1735; ST=$D/chainf.state; touch $ST
T=/mnt/raid/smarton/fasth3-d35u02
i=0
grep -qx t2 $ST || while [ $i -lt 14 ]; do
  i=$((i+1)); bash $P/t1735/send1735d.sh "t2-$i" 400 eros-t2 fl t2-s42 $T/t1735/prompt-woman-pic.txt > /dev/null 2>&1; rc=$?
  echo "$(date '+%F %T') t2-$i rc $rc" >> $D/chainf.log
  [ $rc = 0 ] && { echo t2 >> $ST; break; }
  case $rc in 7|75|255) sleep 60 ;; *) break ;; esac
done
echo "$(date '+%F %T') chain f done/stop" >> $D/chainf.log
