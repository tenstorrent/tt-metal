#!/bin/bash
# task 1937: the check of message id 5106 before a removal on yyz2-c21u08 (read-only).
# run on the box: ssh yyz2-c21u08 bash -s -- <abs path>... < chk1937.sh
# per path one line: CHK <ok|REFUSE> <path> mib=<du> files=<n> notours=<n> outlinks=<n> mounts=<n> open=<n> linked=<n>
set -u
me=$(id -un)
L=$(mktemp -p /mnt/raid/smarton/fasth3-c21u08/tmp lsof1937.XXXXXX) || exit 3
trap 'rm -f -- "$L"' EXIT
# open files, cwd and mapped files of the processes this account may see (no environment is read)
lsof -u "$me" -Fn 2>/dev/null | grep '^n/mnt/raid/smarton/' | cut -c2- | sort -u > "$L"
for P in "$@"; do
  case "$P" in *..*|*//*) echo "CHK REFUSE $P bad-path"; continue;; esac
  [[ "$P" =~ ^/mnt/raid/smarton/fasth3-[A-Za-z0-9._/-]+[A-Za-z0-9._-]$ ]] || { echo "CHK REFUSE $P not-a-fasth3-path"; continue; }
  [ -L "$P" ] && { echo "CHK REFUSE $P is-a-symlink"; continue; }
  [ -e "$P" ] || { echo "CHK REFUSE $P missing"; continue; }
  mib=$(nice -n 19 ionice -c3 du -x -s -B1M -- "$P" | cut -f1)
  files=$(nice -n 19 ionice -c3 find "$P" -xdev -type f | wc -l)
  notours=$(nice -n 19 ionice -c3 find "$P" -xdev ! -user "$me" | wc -l)
  # symlinks whose target is outside the folder (absolute, or relative climbing out)
  outlinks=$(nice -n 19 ionice -c3 find "$P" -xdev -type l -print0 | while IFS= read -r -d '' l; do
      t=$(readlink -m -- "$l"); case "$t" in "$P"|"$P"/*) ;; *) echo "$l -> $t";; esac; done | tee "$L.out" | wc -l)
  mounts=$(findmnt -rn -o TARGET | grep -c -F -- "$P/")
  open=$(grep -c -e "^$P/" -e "^$P\$" "$L")
  linked=$(nice -n 19 ionice -c3 find "$P" -xdev -type f -links +1 | wc -l)
  v=ok; { [ "$notours" -ne 0 ] || [ "$mounts" -ne 0 ] || [ "$open" -ne 0 ]; } && v=REFUSE
  echo "CHK $v $P mib=$mib files=$files notours=$notours outlinks=$outlinks mounts=$mounts open=$open linked=$linked"
  head -3 "$L.out" | sed 's/^/  outlink: /'; rm -f -- "$L.out"
  [ "$open" -ne 0 ] && grep -e "^$P/" -e "^$P\$" "$L" | head -3 | sed 's/^/  open: /'
done
echo CHK_DONE
