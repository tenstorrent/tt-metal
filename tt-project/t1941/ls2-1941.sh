#!/bin/bash
# t1941: second read-only pass on om-f3-gbh02, from cwd=/ (nothing is changed).
cd / || exit 2
T=/mnt/sulphur/fasth3
echo "HOST $(hostname) user $(id -un) $(date -u +%FT%TZ)"
echo "== jobs/ folders (all tasks): count and oldest/newest"
ls -d $T/jobs/*/ 2> /dev/null | wc -l
ls -dt --time-style=+%F $T/jobs/*/ 2> /dev/null | sed -n '1p;$p'
echo "== jobs/ folders not of t1936 (first 12 names)"
ls -d $T/jobs/*/ 2> /dev/null | grep -v '/t1936' | head -n 12
echo "== jobs/t1936*: kb files links notours special"
for d in $T/jobs/t1936*; do
  [ -d "$d" ] && [ ! -L "$d" ] || { echo "SKIP $d"; continue; }
  echo "$d kb=$(du -sx -k "$d" | cut -f1) files=$(find "$d" -xdev -type f | wc -l) links=$(find "$d" -xdev -type l | wc -l) special=$(find "$d" -xdev ! -type f ! -type d ! -type l | wc -l) names=$(ls "$d" | tr '\n' ' ' | cut -c1-160)"
done
echo "== in/t1936.new"
ls -la --time-style=+%FT%T $T/in/t1936.new 2>&1 | head -n 12
echo "== t1936/ and cache/t1936-aside"
ls -la --time-style=+%FT%T $T/t1936 $T/cache/t1936-aside 2>&1 | head -n 14
echo "== top of the lane"
ls -la --time-style=+%FT%T $T | cut -c1-160
echo "== HOLD.last (first line)"
head -n 1 $T/HOLD.last 2> /dev/null | cut -c1-200
echo "== submit.state"
cat $T/submit.state 2> /dev/null
echo "== open files of our user under the lane (names)"
lsof -u "$(id -un)" -Fpcn 2> /dev/null | awk -v t="$T" '/^p/{p=$0}/^c/{c=$0}/^n/{ if (index($0, "n" t "/")==1 || $0 == "n" t) print p, c, $0 }' | cut -c1-220 | head -n 20
echo "== cwd of any process under the lane"
for p in /proc/[0-9]*; do l=$(readlink $p/cwd 2> /dev/null); case $l in $T|$T/*) echo "${p#/proc/} $l $(tr '\0' ' ' < $p/cmdline 2> /dev/null | cut -c1-120)";; esac; done | head -n 10
echo "== job.lock"
ls -la --time-style=+%FT%T $T/job.lock 2>&1; flock -n $T/job.lock true 2> /dev/null && echo "job.lock free" || echo "job.lock held or absent"
echo "== broker"
timeout 20 /usr/local/bin/tt-device-mcp status 2>&1 | sed 's/\x1b\[[0-9;]*[A-Za-z]//g' | head -n 30 | cut -c1-200
echo LS2_END
