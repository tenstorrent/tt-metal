#!/bin/bash
# t1229: read-only check before deleting a top-level build folder of a kept worktree of an ended task.
# Usage: wtcheck1229.sh <tN> <build folder name> ; prints "WTCHECK ok: <path>" (rc 0) or a stop line (rc 3).
# Deletes nothing.
R=/home/smarton/fasth3/tt-metal; W=$R/tt-project/worktrees/${1:?}; B=$W/${2:?}; stop=0
say() { echo "STOP: $*"; stop=1; }
echo "== $B at $(TZ=America/Los_Angeles date '+%Y-%m-%d %H:%M:%S PST')"
case "$2" in build|build_*) ;; *) say "not a build folder name"; esac
[ -d "$W" ] || { echo "STOP: no worktree $W"; exit 3; }
if [ -L "$B" ]; then
  t=$(readlink -f "$B"); echo "symlink -> $(readlink "$B") (resolves to $t)"
  case "$t" in "$W"/*) echo "target inside the worktree";; *) say "symlink target outside the worktree";; esac
elif [ -d "$B" ]; then ls -la "$B" | head -12; else echo "STOP: $B is not a folder"; exit 3; fi
echo "du: $(timeout 120 du -sxm "$B" 2>/dev/null | cut -f1)M; files $(timeout 120 find "$B" -xdev -type f | wc -l)"
echo "btrfs (total exclusive shared, bytes): $(timeout 120 btrfs filesystem du -s --raw "$B" 2>/dev/null | tail -1)"
g=$(git -C "$W" status --porcelain -- "$2" 2>&1 | head -5); [ -n "$g" ] && say "git status names files in it: $g" || echo "git status --porcelain -- $2: empty"
tr=$(git -C "$W" ls-files -- "$2" | head -3); [ -n "$tr" ] && say "tracked files in it: $tr" || echo "git ls-files -- $2: none tracked"
dirs=""; for d in t1123 t1181 t1194 t1195 t1197 t1200 t1224 t1227 t1236 t1239 t1243 t1244 t926 t925 t924 t923 t915 t890; do [ -d "$R/tt-project/$d" ] && dirs="$dirs $R/tt-project/$d"; done
r=$(grep -rlF "worktrees/$1" $dirs 2>/dev/null | head -5); [ -n "$r" ] && say "open task folder names worktrees/$1: $r" || echo "open tasks' folders: no file names worktrees/$1 ($(echo $dirs | wc -w) folders)"
c=$(ls -l /proc/[0-9]*/cwd 2>/dev/null | grep -F "$W" | head -3); [ -n "$c" ] && say "process cwd under it: $c" || echo "process cwd: none under $W"
m=$(for f in /proc/[0-9]*/cmdline; do p=${f#/proc/}; p=${p%/cmdline}; [ "$p" = "$$" ] || [ "$p" = "$BASHPID" ] && continue; a=$(tr '\0' ' ' < "$f" 2>/dev/null) || continue; case "$a" in *"worktrees/$1/"*) case "$a" in *wtcheck1229.sh*) ;; *) echo "pid $p: ${a:0:200}";; esac;; esac; done | head -3); [ -n "$m" ] && say "process command line names it: $m" || echo "process command lines: none names worktrees/$1/"
o=$(timeout 100 lsof +D "$B" 2>/dev/null | head -3); [ -n "$o" ] && say "open files: $o" || echo "lsof +D: empty"
q=$(tt-device-mcp status 2>&1); echo "$q" | grep -qF "worktrees/$1" && say "a broker job names worktrees/$1" || echo "broker status: no job names worktrees/$1 ($(echo "$q" | wc -l) lines read)"
l=$(grep -F "worktrees/$1/" $R/tt-project/t1229/p8/links-all.tsv 2>/dev/null | cut -f1 | sed -n 's#^/home/smarton/fasth3/data/\([^/]*\)/.*#\1#p' | sort | uniq -c | tr '\n' ' ')
if [ -n "$l" ]; then echo "data folder symlinks into worktrees/$1/ live in (count folder): $l"
  for d in $(echo "$l" | tr ' ' '\n' | grep '^t[0-9]'); do n=${d#t}
    grep -qx "$n" $R/tt-project/t1229/p8/open-ids.txt && say "data/$d (links into it) belongs to open task $n"
    [ "$d" != "$1" ] && say "data/$d of another task links into it"
    case " t1060 t1094 t1037 t1066 t707 t1101 t1104 t1022 t1105 t1108 t1109 t1110 t1117 t1029 t940 t1039 t1125 t1124 t1161 t875 t772 t1186 t1202 t1140 t807 t1188 " in *" $d "*) say "data/$d (links into it) is on the never-touch list";; esac
    r2=$(grep -rlF -e "data/$d/" $dirs 2>/dev/null | head -3); [ -n "$r2" ] && say "open task folder names data/$d/: $r2"
  done
else echo "data folder symlink scan: none into worktrees/$1/"; fi
x=$(for o in $R/tt-project/worktrees/*/build $R/tt-project/worktrees/*/python_env; do [ -L "$o" ] && { p=$(readlink -f "$o"); case "$p" in "$W"/*) case "$o" in "$W"/*) ;; *) echo "$o";; esac;; esac; }; done | head -3); [ -n "$x" ] && say "another worktree links into it: $x" || echo "other worktrees: no build or python_env link into $W"
[ $stop = 0 ] && { echo "WTCHECK ok: $B"; exit 0; } || exit 3
