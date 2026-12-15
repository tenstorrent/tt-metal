#!/bin/bash
# task 1937: removal of FastH3's own stale folders on yyz2-c21u08 (order of message id 6345, rule of message id 5106).
# run on the box: ssh yyz2-c21u08 bash -s -- <abs path>... < rm1937.sh
# each path is checked again right before it goes; a path that fails a check stays. nice 19, idle I/O class.
set -u
me=$(id -un)
[ "$#" -ge 1 ] || { echo "RM REFUSE no path"; exit 2; }
KEEP="/mnt/raid/smarton/fasth3-t1895 /mnt/raid/smarton/fasth3-t1841 /mnt/raid/smarton/fasth3-t1936 /mnt/raid/smarton/fasth3-checks /mnt/raid/smarton/fasth3-score
/mnt/raid/smarton/fasth3-t1792/venv /mnt/raid/smarton/fasth3-t1792/src-flash
/mnt/raid/smarton/fasth3-c21u08/t1895 /mnt/raid/smarton/fasth3-c21u08/t1847 /mnt/raid/smarton/fasth3-c21u08/t1841 /mnt/raid/smarton/fasth3-c21u08/t1936
/mnt/raid/smarton/fasth3-c21u08/build-a29b7b89691c /mnt/raid/smarton/fasth3-c21u08/tree-a29b7b89691c /mnt/raid/smarton/fasth3-c21u08/cache/jit /mnt/raid/smarton/fasth3-c21u08/cache/dit
/mnt/raid/smarton/fasth3-c21u08/venv /mnt/raid/smarton/fasth3-c21u08/home /mnt/raid/smarton/fasth3-c21u08/hf-home /mnt/raid/smarton/fasth3-c21u08/in /mnt/raid/smarton/fasth3-c21u08/bin /mnt/raid/smarton/fasth3-c21u08/tasks
/mnt/raid/smarton/fasth3-c21u08/models/minimax-h3/transformer /mnt/raid/smarton/fasth3-c21u08/models/minimax-h3/text_encoder /mnt/raid/smarton/fasth3-c21u08/models/minimax-h3/vae /mnt/raid/smarton/fasth3-c21u08/models/minimax-h3/audio_vae
/mnt/raid/smarton/fasth3-c21u08/models/flash /mnt/raid/smarton/fasth3-c21u08/models/upscaler"
overlap() {  # prints the keep path that $1 is in, at or above
  local p=$1 k
  for k in $KEEP $(cat /mnt/raid/smarton/fasth3-*/KEEP.txt 2>/dev/null | grep '^/'); do
    case "$p/" in "$k"/*) echo "$k"; return;; esac
    case "$k/" in "$p"/*) echo "$k"; return;; esac
  done
}
avail() { df -BM --output=avail /mnt/raid | tail -1 | tr -dc 0-9; }
for P in "$@"; do
  [ -n "$P" ] || { echo "RM REFUSE empty path"; continue; }
  case "$P" in *..*|*//*) echo "RM REFUSE $P bad-path"; continue;; esac
  [[ "$P" =~ ^/mnt/raid/smarton/fasth3-[A-Za-z0-9._/-]+[A-Za-z0-9._-]$ ]] || { echo "RM REFUSE $P not-a-fasth3-path"; continue; }
  # never a top folder itself, and never the folders this task must leave alone
  case "$P" in
    /mnt/raid/smarton/fasth3-[!/]*/?*) ;;
    *) echo "RM REFUSE $P top-folder"; continue;;
  esac
  # the keep set of the spec (tasks 1895, 1936, 1841, 1847, checks, score, today's build, kernel cache, leaves, venv)
  # and every KEEP.txt at the top of a FastH3 folder: a path in, at or above one of them stays
  why=$(overlap "$P")
  [ -n "$why" ] && { echo "RM REFUSE $P keep: $why"; continue; }
  [ -L "$P" ] && { echo "RM REFUSE $P is-a-symlink"; continue; }
  [ -e "$P" ] || { echo "RM REFUSE $P missing"; continue; }
  notours=$(nice -n 19 ionice -c3 find "$P" -xdev ! -user "$me" | wc -l)
  mounts=$(findmnt -rn -o TARGET | grep -c -F -- "$P/")
  open=$(lsof -u "$me" -Fn 2>/dev/null | grep -c -e "^n$P/" -e "^n$P\$")
  if [ "$notours" -ne 0 ] || [ "$mounts" -ne 0 ] || [ "$open" -ne 0 ]; then
    echo "RM REFUSE $P notours=$notours mounts=$mounts open=$open"; continue
  fi
  b=$(avail); t0=$(date -u +%Y-%m-%dT%H:%M:%SZ)
  echo "RM GO $P ($t0, free before ${b} MiB)"
  nice -n 19 ionice -c3 rm -rf --one-file-system -- "$P"; rc=$?
  a=$(avail)
  [ -e "$P" ] && left=yes || left=no
  echo "RM DONE $P rc=$rc still-there=$left free-after=${a}MiB freed=$((a-b))MiB at $(date -u +%H:%M:%SZ)"
done
echo "RM_END free=$(avail)MiB"
