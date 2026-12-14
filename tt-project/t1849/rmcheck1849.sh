#!/bin/bash
# task 1849: check one FastH3 folder (or file) on yyz2-d35u02, then remove it. Read over ssh stdin:
#   ssh yyz2-d35u02 "bash -s -- check|remove <abs path>" < rmcheck1849.sh
# Rule (message id 5106): only our own files, no symlink or mount point to another place inside
# (find -xdev, links never followed), no process of anyone uses it, remove only that folder.
# ALLOW_LINKS=1: symlinks inside were read and rm never follows them. ALLOW_HL=1: hard links were read.
set -u
mode=${1:?mode}; T=${2:?path}
N="nice -n 19 ionice -c 3"
case "$T" in
  /mnt/raid/smarton/fasth3-d35u02/cache/*|/mnt/raid/smarton/fasth3-d35u02/out|/mnt/raid/smarton/fasth3-d35u02/out/*|\
  /mnt/raid/smarton/fasth3-d35u02/t1736|/mnt/raid/smarton/fasth3-d35u02/t1735|/mnt/raid/smarton/fasth3-d35u02/t1812|\
  /mnt/raid/smarton/fasth3-d35u02/models/*|/mnt/raid/smarton/fasth3-t1831) ;;
  *) echo "REFUSE: path outside the task's list: $T"; exit 2;;
esac
case "$T" in *..*|*//*|*/) echo "REFUSE: odd path"; exit 2;; esac
[ -e "$T" ] || { echo "GONE: $T"; exit 3; }
[ -L "$T" ] && { echo "REFUSE: is a symlink"; exit 2; }
R=$(readlink -f -- "$T"); [ "$R" = "$T" ] || { echo "REFUSE: resolves to $R"; exit 2; }
echo "time: $(date '+%F %T %Z')  mode=$mode  path=$T"
echo "avail before MiB: $(df -BM --output=avail /mnt/raid | tail -1 | tr -d ' M')"
size=$($N du -sx --block-size=1M -- "$T" | cut -f1); echo "size MiB: $size"
bad=0
nown=$($N find "$T" -xdev ! -user smarton | wc -l); echo "not owned by smarton: $nown"; [ "$nown" -eq 0 ] || bad=1
nspec=$($N find "$T" -xdev ! -type f ! -type d ! -type l | wc -l); echo "sockets/devices/fifos: $nspec"; [ "$nspec" -eq 0 ] || bad=1
ndev=$($N find "$T" -xdev -exec stat -c %d {} + | sort -u | wc -l); echo "device ids inside (1 = no mount point): $ndev"; [ "$ndev" -le 1 ] || bad=1
nmnt=$(findmnt -rn -o TARGET 2>/dev/null | awk -v t="$T" 'index($0,t)==1 && (length($0)==length(t) || substr($0,length(t)+1,1)=="/")' | wc -l); echo "mount points at or under: $nmnt"; [ "$nmnt" -eq 0 ] || bad=1
nl=$($N find "$T" -xdev -type l | wc -l); echo "symlinks inside: $nl"
if [ "$nl" -gt 0 ]; then
  nout=$($N find "$T" -xdev -type l -printf '%p\n' | while IFS= read -r l; do r=$(readlink -f -- "$l" 2>/dev/null || echo "?"); case "$r" in "$T"/*) ;; *) echo "$l -> $r";; esac; done | tee /dev/stderr 2>/dev/null | wc -l)
  echo "symlinks pointing outside: $nout (rm removes the link, never what it points to)"
  $N find "$T" -xdev -type l -printf '%p -> %l\n' | sed -E 's#/[^/ ]+ -> # -> #' | awk '{print $NF}' | sed -E 's#(/[^/]+/[^/]+/[^/]+).*#\1#' | sort | uniq -c | sort -rn | head -8
  [ "${ALLOW_LINKS:-0}" = 1 ] || { [ "$nout" -eq 0 ] || bad=1; }
fi
nh=$($N find "$T" -xdev -type f -links +1 | wc -l); echo "files with hard-link count over 1: $nh"
if [ "$nh" -gt 0 ]; then $N find "$T" -xdev -type f -links +1 -printf '%n %s %p\n' | head -5; [ "${ALLOW_HL:-0}" = 1 ] || bad=1; fi
# who uses it: every process whose cwd, root, exe, open file, mapping or command line is at or under T
hits=0; unread=0; total=0
for p in /proc/[0-9]*; do
  pid=${p#/proc/}; [ "$pid" = "$$" ] && continue; total=$((total+1))
  if ! ls "$p/fd" >/dev/null 2>&1; then unread=$((unread+1)); fi
  h=$( { readlink "$p/cwd" "$p/root" "$p/exe" 2>/dev/null; find "$p/fd" -maxdepth 1 -type l -printf '%l\n' 2>/dev/null; awk '{print $6}' "$p/maps" 2>/dev/null; tr '\0' '\n' < "$p/cmdline" 2>/dev/null | tr ' =:,' '\n\n\n\n'; } | awk -v t="$T" 'index($0,t)==1 && (length($0)==length(t) || substr($0,length(t)+1,1)=="/")' | sort -u | head -3)
  if [ -n "$h" ]; then
    case "$(tr '\0' ' ' < "$p/cmdline" 2>/dev/null)" in *"bash -s -- $mode $T"*) continue;; esac
    hits=$((hits+1)); echo "IN USE by pid $pid ($(ps -o user=,args= -p "$pid" | cut -c1-150)): $(echo "$h" | head -2 | tr '\n' ' ')"
  fi
done
echo "processes read: $((total-unread)) of $total; fd tables not readable: $unread ($(ps -eo user= | sort | uniq -c | awk '$2!="smarton"{printf "%s:%s ",$2,$1}'))"
echo "processes using it: $hits"; [ "$hits" -eq 0 ] || bad=1
if command -v lsof >/dev/null 2>&1; then nlsof=$(lsof -w -Fn 2>/dev/null | awk -v t="n$T" 'index($0,t)==1' | sort -u | wc -l); echo "lsof names at or under: $nlsof"; [ "$nlsof" -eq 0 ] || bad=1; else echo "lsof: not on the box"; fi
if [ "$bad" -ne 0 ]; then echo "VERDICT: KEEP (a check did not pass)"; exit 4; fi
echo "VERDICT: checks pass"
[ "$mode" = remove ] || exit 0
$N rm -rf --one-file-system -- "$T"; rc=$?
sync -f /mnt/raid 2>/dev/null
[ -e "$T" ] && echo "REMOVE: still there (rm rc=$rc)" || echo "REMOVED: $T ($size MiB, rm rc=$rc)"
echo "avail after MiB: $(df -BM --output=avail /mnt/raid | tail -1 | tr -d ' M')"
