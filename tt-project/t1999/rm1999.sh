#!/bin/bash
# task 1999: removal of FastH3's own finished folders on yyz2-c21u08, to make room for the ErosMax leaf
# (coordinator's word of 13:26 PST 12-16; floor of message id 6345; rule of message id 5106). Form of t1937/rm1937.sh.
# run on the box: ssh yyz2-c21u08 bash -s -- <target GiB> <abs path>... < rm1999.sh
# It stops at the first path once df shows the target; each path is checked again right before it goes; a path that
# fails a check stays. nice 19, idle I/O class.
set -u
me=$(id -un)
target=${1:?target GiB}; shift
[ "$#" -ge 1 ] || { echo "RM REFUSE no path"; exit 2; }
T=/mnt/raid/smarton; L=$T/fasth3-c21u08
KEEP="$T/fasth3-t1895 $T/fasth3-t1841 $T/fasth3-t1936 $T/fasth3-t1792 $T/fasth3-checks $T/fasth3-score
$L/t1895 $L/t1847 $L/t1841 $L/t1936 $L/t1939 $L/t1758 $L/t1999 $L/t2001 $L/t2003 $L/t2010 $L/t2011
$L/build-a29b7b89691c $L/tree-a29b7b89691c $L/tree-bd5ff4ccf50e $L/build-91b739f8f40b $L/tree-b8e76868a126
$L/cache $L/models $L/venv $L/home $L/hf-home $L/in $L/bin $L/tasks $L/jobs $L/quiet $L/tmp $L/uv-cache"
overlap() {  # prints the keep path that $1 is in, at or above
  local p=$1 k
  for k in $KEEP $(cat $T/fasth3-*/KEEP.txt 2> /dev/null | grep '^/'); do
    case "$p/" in "$k"/*) echo "$k"; return;; esac
    case "$k/" in "$p"/*) echo "$k"; return;; esac
  done
}
gib() { echo $(( $(df -B1 --output=avail /mnt/raid | tail -1 | tr -dc 0-9) / 1073741824 )); }
mib() { df -BM --output=avail /mnt/raid | tail -1 | tr -dc 0-9; }
for P in "$@"; do
  g=$(gib)
  [ "$g" -ge "$target" ] && { echo "RM STOP target reached: ${g} GiB free >= ${target}; $P and later paths stay"; break; }
  [ -n "$P" ] || { echo "RM REFUSE empty path"; continue; }
  case "$P" in *..*|*//*) echo "RM REFUSE $P bad-path"; continue;; esac
  [[ "$P" =~ ^/mnt/raid/smarton/fasth3-[A-Za-z0-9._/-]+[A-Za-z0-9._-]$ ]] || { echo "RM REFUSE $P not-a-fasth3-path"; continue; }
  case "$P" in
    /mnt/raid/smarton/fasth3-[!/]*/?*) ;;
    *) echo "RM REFUSE $P top-folder"; continue;;
  esac
  why=$(overlap "$P")
  [ -n "$why" ] && { echo "RM REFUSE $P keep: $why"; continue; }
  [ -L "$P" ] && { echo "RM REFUSE $P is-a-symlink"; continue; }
  [ -e "$P" ] || { echo "RM REFUSE $P missing"; continue; }
  notours=$(nice -n 19 ionice -c3 find "$P" -xdev ! -user "$me" | wc -l)
  mounts=$(findmnt -rn -o TARGET | grep -c -F -- "$P/")
  open=$(lsof -u "$me" -Fn 2> /dev/null | grep -c -e "^n$P/" -e "^n$P\$")
  named=$(ps -eo args= | grep -F -- "$P" | grep -v -e 'grep -F' -e 'bash -s' | wc -l)
  fresh=$(nice -n 19 ionice -c3 find "$P" -xdev -mmin -30 | head -1 | wc -l)
  if [ "$notours" -ne 0 ] || [ "$mounts" -ne 0 ] || [ "$open" -ne 0 ] || [ "$named" -ne 0 ] || [ "$fresh" -ne 0 ]; then
    echo "RM REFUSE $P notours=$notours mounts=$mounts open=$open named-by-process=$named written-in-30-min=$fresh"; continue
  fi
  b=$(mib); t0=$(date -u +%Y-%m-%dT%H:%M:%SZ)
  echo "RM GO $P ($t0, free before ${b} MiB)"
  nice -n 19 ionice -c3 rm -rf --one-file-system -- "$P"; rc=$?
  a=$(mib)
  [ -e "$P" ] && left=yes || left=no
  echo "RM DONE $P rc=$rc still-there=$left free-after=${a}MiB freed=$((a-b))MiB at $(date -u +%H:%M:%SZ)"
done
echo "RM_END free=$(mib)MiB $(gib)GiB target=${target}GiB"
