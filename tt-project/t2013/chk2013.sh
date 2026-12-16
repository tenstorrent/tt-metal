#!/bin/bash
# task 2013: the check of message id 5106 before a removal on yyz2-c21u08 (read-only), sizes by find -xdev.
# run through run2013.sh check <abs path>... (the paths are set by a first line, so no command line carries them).
# per path:
#   CHK <ok|REFUSE> <path> mib=<allocated> free_mib=<what its removal frees: inodes with every link inside>
#       files= notours= outlinks= mounts= open= procs= fresh30= newest_min= small=<n> <KiB>
#   outlink: a symlink inside whose target is outside     open: a path a visible process holds
#   proc:    a command line of anyone that names it (no environment is read)
#   by:      a text file outside it (env, sh, py, list) that names it by full path or as $LANE/<name>
#   kid:     for out and cpu*: each child with free MiB and age in minutes
main() {
  local me LANE now P b pat
  me=$(id -un)
  LANE=/mnt/raid/smarton/fasth3-c21u08
  echo "DF avail_b=$(df -B1 --output=avail /mnt/raid | tail -1 | tr -dc 0-9) epoch=$(date +%s)"
  df -h /mnt/raid | tail -1 | sed 's/^/DFH /'
  ls -d "$LANE"/HOLD* /mnt/raid/smarton/HOLD* "$LANE"/KEEP* /mnt/raid/smarton/*/KEEP.txt 2> /dev/null | sed 's/^/MARK /'
  T=$(mktemp -d -p "$LANE/tmp" chk2013.XXXXXX) || exit 3
  trap 'rm -rf -- "$T"' EXIT
  # open files, cwd and mapped files of every process this account may see
  timeout 120 lsof -Fn 2> /dev/null | grep '^n/mnt/raid/smarton/' | cut -c2- | sort -u > "$T/open"
  ps -eo pid=,user=,args= > "$T/ps"
  find /mnt/raid/smarton/fasth3-* -xdev -maxdepth 4 -type f \
    \( -name '*.env' -o -name '*.sh' -o -name '*.py' -o -name '*.list' -o -name 'KEEP.txt' -o -name 'job*.txt' \) \
    -size -1024k 2> /dev/null > "$T/txt"
  now=$(date +%s)
  sizes() {  # allocated MiB and MiB freed by removal (a hard-linked inode counts only when every link is inside)
    nice -n 19 ionice -c3 find "$1" -xdev -printf '%i %n %b %y\n' 2> /dev/null | awk '
      {c[$1]++; n[$1]=$2; b[$1]=$3; y[$1]=$4}
      END {for (i in c) {t+=b[i]; if (y[i]=="d" || c[i]>=n[i]) e+=b[i]} printf "%d %d", t*512/1048576, e*512/1048576}'
  }
  for P in "$@"; do
    case "$P" in *..*|*//*) echo "CHK REFUSE $P bad-path"; continue;; esac
    [[ "$P" =~ ^/mnt/raid/smarton/fasth3-c21u08/[A-Za-z0-9._/-]+[A-Za-z0-9._-]$ ]] || { echo "CHK REFUSE $P not-in-the-lane"; continue; }
    case "$P" in *1895*) echo "CHK REFUSE $P task-1895-stays"; continue;; esac
    [ -L "$P" ] && { echo "CHK REFUSE $P is-a-symlink"; continue; }
    [ -e "$P" ] || { echo "CHK REFUSE $P missing"; continue; }
    read -r mib free < <(sizes "$P")
    files=$(nice -n 19 find "$P" -xdev -type f | wc -l)
    notours=$(nice -n 19 find "$P" -xdev ! -user "$me" | wc -l)
    nice -n 19 find "$P" -xdev -type l -print0 | while IFS= read -r -d '' l; do
      t=$(readlink -m -- "$l"); case "$t" in "$P"|"$P"/*) ;; *) echo "$l -> $t";; esac; done > "$T/out"
    outlinks=$(wc -l < "$T/out")
    mounts=$(findmnt -rn -o TARGET | grep -c -F -- "$P/")
    open=$(grep -c -e "^$P/" -e "^$P\$" "$T/open")
    P="$P" awk 'i = index($0, ENVIRON["P"]) { r = substr($0, i + length(ENVIRON["P"]), 1); if (r !~ /[A-Za-z0-9._-]/) print }' "$T/ps" > "$T/procs"
    procs=$(wc -l < "$T/procs")
    fresh=$(nice -n 19 find "$P" -xdev -mmin -30 | wc -l)
    newest=$(nice -n 19 find "$P" -xdev -type f -printf '%T@\n' 2> /dev/null | sort -n | tail -1 | cut -d. -f1)
    small=$(nice -n 19 find "$P" -xdev -type f \( -name '*.jsonl' -o -name '*.log' -o -name '*.md' -o -name '*.tsv' -o -name '*.csv' \
        -o -name '*.json' -o -name '*.txt' -o -name '*.rc' -o -name 'rc' \) -size -4096k -printf '%s\n' 2> /dev/null |
        awk '{n++; s+=$1} END {printf "%d %dKiB", n, s/1024}')
    v=ok; { [ "$notours" -ne 0 ] || [ "$mounts" -ne 0 ] || [ "$open" -ne 0 ] || [ "$procs" -ne 0 ] || [ "$fresh" -ne 0 ]; } && v=REFUSE
    echo "CHK $v $P mib=$mib free_mib=$free files=$files notours=$notours outlinks=$outlinks mounts=$mounts open=$open procs=$procs fresh30=$fresh newest_min=$(( (now - ${newest:-0}) / 60 )) small=$small"
    head -4 "$T/out" | sed 's/^/  outlink: /'
    grep -e "^$P/" -e "^$P\$" "$T/open" | head -3 | sed 's/^/  open: /'
    head -3 "$T/procs" | cut -c1-220 | sed 's/^/  proc: /'
    b=${P##*/}
    pat="(${P}|\\\$\\{?(LANE|L|Q|ROOT|BASE|K)\\}?/${P#"$LANE"/})([^A-Za-z0-9._-]|\$)"
    grep -v -F -- "$P/" "$T/txt" | xargs -r -d '\n' grep -l -E -- "$pat" 2> /dev/null | head -8 | sed 's/^/  by: /'
    case "$b" in out|cpu*)
      for k in "$P"/*; do
        [ -e "$k" ] || [ -L "$k" ] || continue
        read -r km kf < <(sizes "$k")
        kt=$(nice -n 19 find "$k" -xdev -printf '%T@\n' 2> /dev/null | sort -n | tail -1 | cut -d. -f1)
        echo "  kid: $k free_mib=$kf age_min=$(( (now - ${kt:-0}) / 60 ))"
      done;;
    esac
  done
  echo CHK_DONE
}
main "$@" < /dev/null
