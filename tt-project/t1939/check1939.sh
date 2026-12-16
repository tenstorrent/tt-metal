#!/bin/bash
# read-only checks before removing FastH3's own folder of task 1792 (message id 5106's rule)
D=/mnt/raid/smarton/fasth3-t1792
echo "host=$(hostname) user=$(id -un) at=$(TZ=America/Los_Angeles date '+%m-%d %H:%M:%S %Z')"
if [ ! -e "$D" ]; then echo "FOLDER: absent"; fi
ls -ld "$D" 2>&1
echo "== processes of anyone naming it (command line)"
ps -eo pid,user,args | grep -F 'fasth3-t1792' | grep -v -F 'grep -F' | cut -c1-300
echo "naming count=$(ps -eo pid,user,args | grep -F 'fasth3-t1792' | grep -v -F 'grep -F' | grep -v -F check1939 | wc -l)"
echo "== our own processes: working folder or open files inside"
n=0
for p in $(ps -u "$(id -u)" -o pid=); do
  c=$(readlink "/proc/$p/cwd" 2>/dev/null)
  case "$c" in "$D"|"$D"/*) echo "cwd pid=$p $c"; n=$((n+1));; esac
  e=$(readlink "/proc/$p/exe" 2>/dev/null)
  case "$e" in "$D"/*) echo "exe pid=$p $e"; n=$((n+1));; esac
  for f in /proc/$p/fd/*; do t=$(readlink "$f" 2>/dev/null); case "$t" in "$D"|"$D"/*) echo "fd pid=$p $t"; n=$((n+1));; esac; done
  if grep -q -F "$D/" "/proc/$p/maps" 2>/dev/null; then echo "map pid=$p"; n=$((n+1)); fi
done
echo "own users count=$n"
echo "== other accounts: readable working folders inside"
m=0
for p in $(ps -e -o pid=); do c=$(readlink "/proc/$p/cwd" 2>/dev/null); case "$c" in "$D"|"$D"/*) echo "cwd pid=$p"; m=$((m+1));; esac; done
echo "any-account cwd count=$m (unreadable ones of other accounts are not counted)"
echo "== keep lists"
for k in /mnt/raid/smarton/*/KEEP.txt; do [ -e "$k" ] && { echo "KEEP file: $k"; grep -n -F 't1792' "$k" | cut -c1-200; }; done
echo "keep files naming it=$(grep -l -F 't1792' /mnt/raid/smarton/*/KEEP.txt 2>/dev/null | wc -l)"
echo "== ownership, links, mounts (find -xdev, no following of links)"
echo "entries=$(find "$D" -xdev | wc -l) not-ours=$(find "$D" -xdev ! -user "$(id -un)" | wc -l)"
find "$D" -xdev ! -user "$(id -un)" | head -n 5
echo "bytes=$(find "$D" -xdev -type f -printf '%s\n' | awk '{s+=$1} END {printf "%d", s}')"
echo "symlinks=$(find "$D" -xdev -type l | wc -l)"
echo "symlinks leading outside:"
find "$D" -xdev -type l -print0 | while IFS= read -r -d '' l; do t=$(readlink -m -- "$l" 2>/dev/null) ; r=$(realpath -m -- "$l" 2>/dev/null); case "$r" in "$D"|"$D"/*) ;; *) echo "  $l -> $(readlink -- "$l")";; esac; done | head -n 40
echo "hard links >1 (files): $(find "$D" -xdev -type f -links +1 | wc -l)"
echo "mount points at or under it:"
grep -F " $D" /proc/self/mountinfo | cut -c1-200
awk -v d="$D" '{ if (index($5, d"/")==1 || $5==d) print "  MOUNT " $5 }' /proc/self/mountinfo
echo "dirs on another device: $(find "$D" -type d ! -xdev 2>/dev/null | wc -l) (n/a)"
dev0=$(stat -c %d "$D"); echo "device of top=$dev0; dirs with other device=$(find "$D" -xdev -type d -printf '%D\n' | grep -v -x "$dev0" | wc -l)"
echo "top level:"; ls -la "$D" | cut -c1-160 | head -n 30
echo "== disk"
df -h /mnt/raid | cut -c1-160
df -B1 --output=avail /mnt/raid | tail -n 1
echo "== lane folder t1847"
ls -la /mnt/raid/smarton/fasth3-c21u08/t1847 2>&1 | cut -c1-160 | head -n 12
echo CHECK-END
