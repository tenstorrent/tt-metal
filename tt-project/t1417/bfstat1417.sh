#!/bin/bash
# Task 1417: one capped look at the Beanfield renders (read-only). usage: bfstat1417.sh [box...]
for b in ${@:-yyz2-c28u02 yyz2-c28u08 yyz2-c31u02}; do
  echo "== $b"
  timeout 40 ssh -o BatchMode=yes -o ConnectTimeout=15 "$b" 'B=/home/smarton/fasth3-ref1417; ls $B/*.done 2>/dev/null | tr "\n" " "; echo; wc -l < $B/results.txt 2>/dev/null; tail -n 6 $B/results.txt 2>/dev/null | cut -c1-330; echo -- rows; tail -n 3 $B/rows.txt 2>/dev/null | cut -c1-260; echo -- log; tail -n 3 $B/driver.log 2>/dev/null | cut -c1-260; ls $B/job 2>/dev/null | tr "\n" " "; echo; timeout 10 du -sh $B/models 2>/dev/null | cut -f1; uptime; df -h /home | tail -1' 2>&1 | head -c 2600
done
