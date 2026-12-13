#!/bin/bash
# FastH3 task 1780: remove task 1762's folder and its two scoring folders on yyz2-c21u08.
# Runs ON the box, under `ttp lock yyz2-c21u08`:  ssh yyz2-c21u08 bash -s < remove1780.sh
# Before each removal the checks of message 5106: the folder holds only our own files, nothing
# inside is a symlink or mount point to another place (find -xdev, links never followed), and no
# process uses it; and the 15:40 PST safety line: nothing in the lane's bin/, tasks/, jobs/ names it.
# A folder that fails a check is left as it is (REFUSED <folder>: <why>) and the script ends 3.
# The removal itself runs at nice 19, io class idle, and never crosses a file system.
set -u -o pipefail
T=/mnt/raid/smarton/fasth3-c21u08
FOLDERS="$T/t1762 $T/t1758/in-t3dev.list-e09c0c18 $T/t1758/out/in-t3dev.list-e09c0c18"
me=$(id -un)
rc=0
end() { echo "df after: $(df -k --output=used,avail /mnt/raid | tail -1)"; echo "REMOVE-END rc=$1"; exit "$1"; }
echo "host $(hostname) user $me at $(date -u '+%F %T') UTC load $(cut -d' ' -f1-3 /proc/loadavg)"
echo "df before: $(df -k --output=used,avail /mnt/raid | tail -1)"
[ "$me" = smarton ] || { echo "REFUSED all: the user here is $me"; end 4; }
[ "$(realpath -e "$T" 2>/dev/null)" = "$T" ] || { echo "REFUSED all: $T is not a plain path"; end 4; }

# why_not <folder>: prints the first reason not to remove it; prints nothing when every check passes
why_not() {
  local d=$1 n x pl p l t
  [ -L "$d" ] && { echo "it is a symlink"; return; }
  [ -d "$d" ] || { echo "it is not a folder"; return; }
  [ "$(realpath -e "$d")" = "$d" ] || { echo "it resolves to another path"; return; }
  mountpoint -q "$d" && { echo "it is a mount point"; return; }
  n=$(findmnt -rn -o TARGET | grep -cF "$d/" || true)
  [ "$n" = 0 ] || { echo "$n mount point(s) inside"; return; }
  # only our own files, one file system
  n=$(timeout 120 find "$d" -xdev ! -user "$me" -printf x | wc -c) || { echo "the owner scan failed"; return; }
  [ "$n" = 0 ] || { echo "$n file(s) inside are not ours"; return; }
  n=$(timeout 120 find "$d" -printf '%D\n' | sort -u | wc -l) || { echo "the device scan failed"; return; }
  [ "$n" = 1 ] || { echo "$n file systems inside"; return; }
  # every symlink inside ends inside (the staged tree has relative links of the repo itself)
  while IFS= read -r -d '' l; do
    t=$(realpath -m -- "$l" 2>/dev/null) || t="?"
    case "$t" in "$d"/*) ;; *) echo "symlink $l leads to $t"; return ;; esac
  done < <(timeout 120 find "$d" -xdev -type l -print0)
  # processes of every user: a command line that names it (taken before any filter process exists)
  pl=$(ps -eo pid=,user=,args=) || { echo "the process list failed"; return; }
  x=$(grep -F -- "$d" <<<"$pl" | head -3 || true)
  [ -z "$x" ] || { echo "a process names it: $(echo "$x" | cut -c1-200 | tr '\n' ';')"; return; }
  # processes whose cwd, program, open file or mapped file is inside (readable for our own only)
  for p in /proc/[0-9]*; do
    for l in "$p/cwd" "$p/exe" "$p"/fd/*; do
      t=$(readlink "$l" 2>/dev/null) || continue
      case "$t" in "$d"|"$d"/*) echo "process ${p#/proc/} ($(tr '\0' ' ' < "$p/cmdline" 2>/dev/null | cut -c1-120)) has $t open"; return ;; esac
    done
    if grep -qF -- "$d/" "$p/maps" 2>/dev/null; then echo "process ${p#/proc/} maps a file inside"; return; fi
  done
  # containers we may list without sudo: none mounts the folder, something inside it, or the lane
  if x=$(timeout 20 docker ps -q 2>/dev/null) && [ -n "$x" ]; then
    x=$(timeout 30 docker inspect --format '{{.Name}}{{range .Mounts}} {{.Source}}{{end}}' $x 2>/dev/null | grep -E "(^| )($d(/| |\$)|$T( |\$))" | head -2 || true)
    [ -z "$x" ] || { echo "a container mounts it: $(echo "$x" | cut -c1-200 | tr '\n' ';')"; return; }
  fi
  # the lane's queue and tools: no file there names it
  x=$(timeout 120 grep -rIlF -- "$d" "$T/bin" "$T/tasks" "$T/jobs" 2>/dev/null | head -3); n=$?
  [ "$n" -le 1 ] || { echo "the scan of the lane's bin, tasks and jobs failed (rc $n)"; return; }
  [ -z "$x" ] || { echo "a lane file names it: $(echo "$x" | tr '\n' ' ')"; return; }
}

for d in $FOLDERS; do
  if [ ! -e "$d" ] && [ ! -L "$d" ]; then echo "ABSENT $d"; continue; fi
  kb=$(timeout 300 du -sxk "$d" 2>/dev/null | cut -f1); files=$(timeout 120 find "$d" -xdev -type f 2>/dev/null | wc -l)
  links=$(timeout 120 find "$d" -xdev -type f -links +1 2>/dev/null | wc -l)
  why=$(why_not "$d")
  if [ -n "$why" ]; then echo "REFUSED $d: $why"; rc=3; continue; fi
  echo "CHECKS-PASS $d: ${kb:-?} KB, $files files ($links of them hard links shared with another tree), others' processes: $(ps -eo user= | grep -vc "^$me\$") (command lines read; their open files need root)"
  t0=$(date +%s)
  nice -n 19 ionice -c3 rm -rf --one-file-system -- "$d"; r=$?
  if [ -e "$d" ] || [ "$r" != 0 ]; then echo "REFUSED $d: rm ended $r and the folder is $([ -e "$d" ] && echo still there || echo gone)"; rc=5; continue; fi
  echo "REMOVED $d ${kb:-?} KB $files files in $(( $(date +%s) - t0 )) s"
done
echo "left in t1758: $(ls "$T/t1758" 2>/dev/null | tr '\n' ' ')"
echo "t1757 tree still there: $([ -d "$T/t1757/tree-3dba04a274bc" ] && echo yes || echo no)"
end "$rc"
