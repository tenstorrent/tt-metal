#!/bin/sh
# Task 1945: gated removal of one of FastH3's own folders on yyz2-d26u08 (removal rule, message id 5106).
# Run: ssh <box> 'nice -n 19 sh -s <go|dry> <folder> [<symlink, relative to the folder> ...]' < rm1945.sh
# go: unlink the named symlinks (the links themselves, never their targets), then stop unless the folder is a plain
# directory of smarton's with 0 entries not owned by smarton, 0 unreadable dirs, 0 mount points at or under it,
# 0 dirs on another device, 0 symlinks whose own target is outside it (find -xdev, no following of links) and
# 0 processes with cwd, exe, command line, open file or map in it (no process environment is read).
# Then df, rm -rf --one-file-system of that folder only, df. dry: the same reads, no change.
set -u
MODE=$1; F=$2; shift 2
case "$MODE" in go|dry) ;; *) echo "STOP: mode"; exit 3;; esac
case "$F" in /home/smarton/fasth3-t1841|/home/smarton/fasth3-t1870) ;; *) echo "STOP: $F is not a folder of this task"; exit 3;; esac
[ "$(id -un)" = smarton ] || { echo "STOP: not account smarton"; exit 3; }
[ -d "$F" ] && [ ! -L "$F" ] || { echo "STOP: $F is not a plain directory"; exit 3; }
[ "$(stat -c %U "$F")" = smarton ] || { echo "STOP: $F is not smarton's"; exit 3; }
echo "host=$(hostname) $(date -u +%FT%TZ) mode=$MODE folder=$F load=$(cut -d' ' -f1-3 /proc/loadavg)"
for l in "$@"; do
  case "$l" in /*|*..*|"") echo "STOP: bad link name $l"; exit 3;; esac
  [ -L "$F/$l" ] || { echo "STOP: $F/$l is not a symlink; nothing removed"; exit 3; }
done
for l in "$@"; do
  echo "link $l -> $(readlink "$F/$l")"
  if [ "$MODE" = go ]; then rm -- "$F/$l" || { echo "STOP: unlink of $l failed"; exit 3; }; fi
done
nown=$(find "$F" -xdev ! -user smarton -print 2>/dev/null | wc -l)
unread=$(find "$F" -xdev -type d \( ! -readable -o ! -executable \) 2>/dev/null | wc -l)
nmnt=$(awk -v f="$F" '$5==f || index($5, f"/")==1' /proc/self/mountinfo | wc -l)
d0=$(stat -c %d "$F")
ndev=$(find "$F" -xdev -type d -exec stat -c '%d %n' {} + 2>/dev/null | awk -v d="$d0" '$1!=d' | wc -l)
find "$F" -xdev -type l -printf '%p\t%l\n' 2>/dev/null | while IFS="$(printf '\t')" read -r l t; do
  case "$t" in /*) r=$(realpath -m -s "$t");; *) r=$(realpath -m -s "$(dirname "$l")/$t");; esac
  case "$r" in "$F"|"$F"/*) ;; *) echo "OUTSIDE ${l#$F/} -> $t";; esac
done > /tmp/rm1945.$$.out
nout=$(wc -l < /tmp/rm1945.$$.out); head -20 /tmp/rm1945.$$.out | cut -c1-200; rm -f /tmp/rm1945.$$.out
use=0; n=0; me=$$
for p in /proc/[0-9]*; do
  pid=${p#/proc/}; [ "$pid" = "$me" ] && continue
  n=$((n+1))
  c=$(readlink "$p/cwd" 2>/dev/null); e=$(readlink "$p/exe" 2>/dev/null); a=$(tr '\0' ' ' < "$p/cmdline" 2>/dev/null)
  case "$a" in "sh -s $MODE $F"*) continue;; esac
  fd=""
  for l in "$p"/fd/*; do t=$(readlink "$l" 2>/dev/null); case "$t" in "$F"|"$F"/*) fd="$t"; break;; esac; done
  mp=$(grep -m1 -o "$F/[^ ]*" "$p/maps" 2>/dev/null)
  case "$c|$e|$a|$fd|$mp" in *"$F"*) use=$((use+1)); echo "USE pid=$pid user=$(stat -c %U "$p" 2>/dev/null) cwd=$c exe=$(echo "$e" | cut -c1-90) fd=$(echo "$fd" | cut -c1-100) map=$(echo "$mp" | cut -c1-100) cmd=$(echo "$a" | cut -c1-160)";; esac
done 2>/dev/null
echo "CHECK $F: files=$(find "$F" -xdev -type f | wc -l) symlinks=$(find "$F" -xdev -type l | wc -l) not-owned=$nown unreadable-dirs=$unread mounts=$nmnt other-device-dirs=$ndev outside-links=$nout use=$use procs=$n"
[ "$MODE" = go ] || { echo "DRY: nothing changed"; exit 0; }
if [ "$nown" != 0 ] || [ "$unread" != 0 ] || [ "$nmnt" != 0 ] || [ "$ndev" != 0 ] || [ "$nout" != 0 ] || [ "$use" != 0 ]; then
  echo "STOP: a check is not 0; the folder is not removed"; exit 4
fi
echo "DF_BEFORE $(df -B1 --output=size,used,avail,pcent,target /home/smarton | tail -1)"; df -h /home/smarton | tail -1
rm -rf --one-file-system -- "$F"; rc=$?
echo "RM rc=$rc exists=$([ -e "$F" ] && echo yes || echo no) $(date -u +%FT%TZ)"
echo "DF_AFTER $(df -B1 --output=size,used,avail,pcent,target /home/smarton | tail -1)"; df -h /home/smarton | tail -1
echo "== end"
