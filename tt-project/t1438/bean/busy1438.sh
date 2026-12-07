#!/usr/bin/env bash
# Task 1438: a read-only look at a Beanfield box, run as `ssh BOX bash -s < busy1438.sh`. One line per finding that
# keeps our render off the box before the start or, for "process not ours" on the reserve serving box, stops it.
# No output: no other FastH3 render folder, and nothing but the weka client and small system processes runs.
T=/home/smarton/fasth3-ref1438
ls -d /home/smarton/fasth3-ref* 2> /dev/null | grep -v "^$T\$" | sed 's/^/other FastH3 render folder: /'
ps -eo pid,pcpu,rss,user,args --sort=-rss | awk -v own="$T" '
  NR > 1 && index($0, own) == 0 && $5 !~ /weka/ && $5 !~ /^(awk|ps)$/ && ($2 > 100 || $3 > 4194304 || $0 ~ /tt-smi|pytest|burnin|stress-ng/) {
    printf "process not ours: pid %s, %s %% cpu, %d GB, user %s, %s\n", $1, $2, $3 / 1048576, $4, substr($5 " " $6 " " $7, 1, 80)
    if (++n >= 3) exit
  }'
exit 0
