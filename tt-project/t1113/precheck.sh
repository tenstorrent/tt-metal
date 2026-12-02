#!/bin/bash
# Both pre-delete checks of task #1113 for one absolute path under the data folder; read-only.
# Appends its output to checks.log beside it. Exit 0 only when both checks are clean for that path.
p=${1:?absolute path}; S=${2:?dir for saved task records}
H=$(cd "$(dirname "$0")" && pwd)
case $p in /home/smarton/fasth3/data/t[0-9]*/*) ;; *) echo "not a subfolder of a task data folder: $p"; exit 2;; esac
n=$(echo "$p" | cut -d/ -f6)
{
echo "=== $(TZ=America/Los_Angeles date '+%F %H:%M:%S %Z') pre-delete checks for $p"
mkdir -p "$S"; for i in 1108 1109 1110 1112; do ttp task FastH3 show $i > "$S/$i.txt" 2>&1; done
echo "--- check (a): the name $n in the records and tN folders of #1108 #1109 #1110 #1112 and in harness/bin"
"$H/namecheck.sh" "$n" "$S"
echo "--- check (b): symlinks under data and private (find -maxdepth 6 as ordered, and all depths), readlink -f each"
timeout 60 find /home/smarton/fasth3/data /home/smarton/fasth3/private -maxdepth 6 -type l > "$H/symlinks-raw.txt"; r1=$?
timeout 60 find /home/smarton/fasth3/data /home/smarton/fasth3/private -type l > "$H/symlinks-all-depths.txt"; r2=$?
echo "find rc: maxdepth-6 $r1 ($(wc -l < "$H/symlinks-raw.txt") links), all depths $r2 ($(wc -l < "$H/symlinks-all-depths.txt") links)"
while IFS= read -r l; do printf '%s\t%s\t%s\n' "$l" "$(readlink -f -- "$l")" "$(readlink -- "$l")"; done < "$H/symlinks-all-depths.txt" > "$H/symlinks-all-resolved.tsv"
"$H/linkcheck.py" "$p"; b=$?
"$H/linkcheck.py" "/home/smarton/fasth3/data/$n" | head -12
echo "--- extra: processes with their working directory or an open file under the path"
o=$(find /proc -maxdepth 3 \( -path '/proc/[0-9]*/cwd' -o -path '/proc/[0-9]*/fd/*' \) -lname "$p*" 2>/dev/null | head -5); echo "${o:-none}"
[ $r1 = 0 ] && [ $r2 = 0 ] && [ $b = 0 ] && [ -z "$o" ] && echo "RESULT $p: (b) clean" || echo "RESULT $p: NOT clean"
} 2>&1 | tee -a "$H/checks.log"
