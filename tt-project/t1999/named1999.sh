#!/bin/bash
# task 1999: who names a removal candidate on yyz2-c21u08, and what a copy would keep from it (read-only).
# run on the box: ssh yyz2-c21u08 bash -s -- <abs path>... < named1999.sh   (after t1937/chk1937.sh on the same paths)
# per path: NAMED <path> files=<n> procs=<n> newest_min=<age of its newest file> small=<n files> <KiB>
#   by:   a text file outside the folder (env, script, list) that names it by full path or as $LANE/<name>
#   proc: a command line that names it (no environment is read)
#   kid:  for a folder that other tasks write into (out, tmp, cpu*): its children with MiB and age in minutes
set -u
LANE=/mnt/raid/smarton/fasth3-c21u08
echo "DF $(df -B1 --output=avail /mnt/raid | tail -1 | tr -dc 0-9) $(date +%s)"
[ -s "$LANE/models/erosmax-v1/v1t.safetensors" ] && echo "V1T have" || echo "V1T gone"
ls -d "$LANE"/HOLD* /mnt/raid/smarton/HOLD* 2> /dev/null | sed 's/^/HOLDFILE /'
ls -d "$LANE"/cache/dit/minimax-h3/.*staging* 2> /dev/null | sed 's/^/STAGING /'
F=$(mktemp -p "$LANE/tmp" named1999.XXXXXX) || exit 3
trap 'rm -f -- "$F"' EXIT
find /mnt/raid/smarton/fasth3-* -xdev -maxdepth 4 -type f \
  \( -name '*.env' -o -name '*.sh' -o -name '*.py' -o -name '*.list' -o -name 'KEEP.txt' -o -name 'job*.txt' \) -size -1024k 2> /dev/null > "$F"
now=$(date +%s)
for P in "$@"; do
  [ -d "$P" ] || { echo "NAMED $P missing"; continue; }
  b=${P##*/}
  pat="(${P}|\\\$\\{?(LANE|L|Q|ROOT|BASE|K)\\}?/${b})([^A-Za-z0-9._-]|\$)"
  by=$(grep -v -F -- "$P/" "$F" | xargs -r -d '\n' grep -l -E -- "$pat" 2> /dev/null | head -8)
  procs=$(ps -eo pid=,user=,args= | grep -F -- "$P" | grep -v -e 'grep -F' -e named1999 | head -5)
  newest=$(nice -n 19 find "$P" -xdev -type f -printf '%T@\n' 2> /dev/null | sort -n | tail -1 | cut -d. -f1)
  small=$(nice -n 19 find "$P" -xdev -type f \( -name '*.jsonl' -o -name '*.log' -o -name '*.md' -o -name '*.tsv' -o -name '*.csv' \
      -o -name '*.json' -o -name '*.txt' -o -name '*.rc' -o -name 'rc' \) -size -4096k -printf '%s\n' 2> /dev/null |
      awk '{n++; s+=$1} END {printf "%d %dKiB", n, s/1024}')
  echo "NAMED $P files=$(printf '%s\n' "$by" | grep -c .) procs=$(printf '%s\n' "$procs" | grep -c .) newest_min=$(( (now - ${newest:-0}) / 60 )) small=$small"
  printf '%s\n' "$by" | grep . | sed 's/^/  by: /'
  printf '%s\n' "$procs" | grep . | cut -c1-200 | sed 's/^/  proc: /'
  case "$b" in out|tmp|cpu*)
    for k in "$P"/*; do
      [ -e "$k" ] || continue
      m=$(nice -n 19 find "$k" -xdev -type f -printf '%s\n' 2> /dev/null | awk '{s+=$1} END {printf "%d", s/1048576}')
      t=$(nice -n 19 find "$k" -xdev -printf '%T@\n' 2> /dev/null | sort -n | tail -1 | cut -d. -f1)
      echo "  kid: $k mib=$m age_min=$(( (now - ${t:-0}) / 60 ))"
    done;;
  esac
done
echo NAMED_DONE
