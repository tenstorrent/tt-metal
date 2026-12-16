#!/bin/bash
# task 2013: remove done FastH3 tasks' folders on yyz2-c21u08 until /mnt/raid has the target free.
# run through run2013.sh rm <target GiB> <abs path>... (paths in the order to remove; set by a first line).
# Only the folders the task's list names are accepted. Per path the checks of message id 5106 run again right
# before the removal (own files only, no mount inside, no process of anyone holds or names it, nothing written
# in the last 30 minutes). Symlinks that point outside are unlinked by name first (targets untouched), as tasks
# 1944 and 1939 did, and each is printed. df is read before and after each removal. Nothing else is touched.
main() {
  local me LANE want P
  me=$(id -un)
  LANE=/mnt/raid/smarton/fasth3-c21u08
  want=$1; shift
  [[ "$want" =~ ^[0-9]+$ ]] || { echo "RM REFUSE target"; exit 2; }
  avail() { df -B1M --output=avail /mnt/raid | tail -1 | tr -dc 0-9; }
  T=$(mktemp -d -p "$LANE/tmp" rm2013.XXXXXX) || exit 3
  trap 'rm -rf -- "$T"' EXIT
  for P in "$@"; do
    a=$(avail)
    [ "$a" -ge $(( want * 1024 )) ] && { echo "RM STOP reached free_mib=$a want_gib=$want (not removed: $P)"; continue; }
    case "$P" in *..*|*//*) echo "RM REFUSE $P bad-path"; continue;; esac
    case "$P" in *1895*) echo "RM REFUSE $P task-1895-stays"; continue;; esac
    [[ "$P" =~ ^/mnt/raid/smarton/fasth3-c21u08/(t924|t1757|t1686|t1712|t1700|cpu1917|build-a29b7b89691c|build-f1d42f712847|out/[A-Za-z0-9._-]+)$ ]] ||
      { echo "RM REFUSE $P not-on-the-list"; continue; }
    [ -L "$P" ] && { echo "RM REFUSE $P is-a-symlink"; continue; }
    [ -e "$P" ] || { echo "RM REFUSE $P missing"; continue; }
    notours=$(find "$P" -xdev ! -user "$me" | wc -l)
    mounts=$(findmnt -rn -o TARGET | grep -c -F -- "$P/")
    open=$(timeout 120 lsof -Fn 2> /dev/null | grep -c -e "^n$P/" -e "^n$P\$")
    procs=$(ps -eo pid=,user=,args= | P="$P" awk 'i = index($0, ENVIRON["P"]) { r = substr($0, i + length(ENVIRON["P"]), 1); if (r !~ /[A-Za-z0-9._-]/) n++ } END { print n + 0 }')
    fresh=$(find "$P" -xdev -mmin -30 | wc -l)
    if [ "$notours" -ne 0 ] || [ "$mounts" -ne 0 ] || [ "$open" -ne 0 ] || [ "$procs" -ne 0 ] || [ "$fresh" -ne 0 ]; then
      echo "RM REFUSE $P notours=$notours mounts=$mounts open=$open procs=$procs fresh30=$fresh"; continue
    fi
    find "$P" -xdev -type l -print0 | while IFS= read -r -d '' l; do
      t=$(readlink -m -- "$l"); case "$t" in "$P"|"$P"/*) ;; *) [ -L "$l" ] && rm -f -- "$l" && echo "  UNLINK $l -> $t";; esac; done
    left=$(find "$P" -xdev -type l -print0 | while IFS= read -r -d '' l; do
      t=$(readlink -m -- "$l"); case "$t" in "$P"|"$P"/*) ;; *) echo x;; esac; done | wc -l)
    [ "$left" -ne 0 ] && { echo "RM REFUSE $P outlinks-left=$left"; continue; }
    echo "RM GO $P free_mib_before=$a $(date '+%H:%M:%S %Z')"
    nice -n 19 ionice -c3 rm -rf --one-file-system -- "$P"; rc=$?
    z=$(avail)
    echo "RM DONE $P rc=$rc free_mib_after=$z freed_mib=$(( z - a )) gone=$([ -e "$P" ] && echo no || echo yes)"
  done
  echo "RM_END free_mib=$(avail) $(date '+%H:%M:%S %Z')"
  df -h /mnt/raid | tail -1 | sed 's/^/DFH /'
}
main "$@" < /dev/null
