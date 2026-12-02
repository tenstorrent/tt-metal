#!/bin/bash
# t1141: read-only pre-delete checks (a)-(e) of the spec for one folder. Prints one verdict line
# "OK <path> <G>" or "SKIP <path> <reason>"; details go to stdout before it. Deletes nothing.
# usage: check1141.sh <absolute folder under /home/smarton/fasth3/data> [symlink list file]
P=${1%/}
L=${2:-/home/smarton/fasth3/tt-metal/tt-project/t1141/symlinks-all.txt}
R=/home/smarton/fasth3/tt-metal
case $P in /home/smarton/fasth3/data/t[0-9]*/*) ;; *) echo "SKIP $P not a task sub-folder of the data folder"; exit 1;; esac
[ -d "$P" ] && [ ! -L "$P" ] || { echo "SKIP $P not a real folder"; exit 1; }
N="nice -n 19 taskset -c 16-31"
echo "== $P"
# (a) look at the target
ls -la "$P" | head -12
size=$($N timeout 300 du -s --block-size=G "$P" 2>/dev/null | cut -f1)
[ -n "$size" ] || { echo "SKIP $P size scan timed out"; exit 1; }
# (d) last write: newest mtime of any file or folder must be over 24 h old. A ctime inside 24 h also
# refuses, unless it is at or after T0 (1796207410, 2026-12-02 02:30:10 PST, the start of t1141's own deletes):
# removing a hard-linked copy of a jit cache bumps the ctime of the shared files in every other copy.
T0=1796207410
newest=$($N timeout 300 find "$P" -printf '%T@ %C@ %p\n' 2>/dev/null | awk -v t0=$T0 '{if($1>m){m=$1;f=$3} if($2<t0 && $2>c){c=$2;g=$3}} END{printf "%d %d %s %s", m, c, f, g}')
nt=$(echo "$newest" | cut -d' ' -f1); ct=$(echo "$newest" | cut -d' ' -f2)
[ -n "$nt" ] && [ "$nt" -gt 0 ] || { echo "SKIP $P no file times read"; exit 1; }
echo "size $size, newest write $(TZ=America/Los_Angeles date -d @"$nt" '+%F %H:%M %Z') ($(echo "$newest" | cut -d' ' -f3)), newest other change before our deletes $(TZ=America/Los_Angeles date -d @"$ct" '+%F %H:%M %Z')"
now=$(date +%s)
[ $((now - nt)) -gt 86400 ] || { echo "SKIP $P written in the last 24 h"; exit 1; }
[ $((now - ct)) -gt 86400 ] || { echo "SKIP $P changed (ctime) in the last 24 h before our deletes"; exit 1; }
rel=${P#/home/smarton/fasth3/data/}
hits=$(grep -rIlF -e "$rel" $(cat $R/tt-project/t1141/grep-dirs.txt) 2>/dev/null | head -5)
[ -z "$hits" ] || { echo "SKIP $P named by open task files: $(echo $hits)"; exit 1; }
# (c) no symlink resolves into it
[ -s "$L" ] || { echo "SKIP $P no symlink list at $L"; exit 1; }
links=$(awk -F' -> ' -v p="$P" '{s=$1; t=$2; if (index(s, p"/")==1) next; if (t==p || index(t, p"/")==1) print s}' "$L" | head -5)
[ -z "$links" ] || { echo "SKIP $P symlinks resolve into it: $(echo $links)"; exit 1; }
# (e) no running process has a file open in it
out=$(timeout 60 lsof +D "$P" 2>/dev/null); rc=$?
[ $rc -ne 124 ] || { echo "SKIP $P lsof did not finish"; exit 1; }
[ -z "$out" ] || { echo "$out" | head -5; echo "SKIP $P a process has files open in it"; exit 1; }
echo "OK $P $size"
