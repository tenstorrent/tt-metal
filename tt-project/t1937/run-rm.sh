#!/bin/bash
# task 1937: one removal batch on yyz2-c21u08. usage: run-rm.sh <tag> <abs path>...
# log: tt-project/t1937/removed-<tag>.log (the RM lines of rm1937.sh, with free space before and after each path)
set -u
cd "$(dirname "$0")" || exit 1
tag=${1:?tag}; shift
[ "$#" -ge 1 ] || { echo "no path"; exit 2; }
for p in "$@"; do [ -n "$p" ] || { echo "empty path"; exit 2; }; done
{
  echo "== $(TZ=America/Los_Angeles date '+%Y-%m-%d %H:%M:%S PST') batch $tag: $*"
  # command lines of the processes this account may see that name one of the paths (the patterns go by stdin)
  printf '%s\n' "$@" | timeout 60 ssh -o BatchMode=yes -o ConnectTimeout=12 yyz2-c21u08 'pat=$(mktemp -p /mnt/raid/smarton/fasth3-c21u08/tmp pat1937.XXXXXX) && cat > "$pat" && n=$(ps -eo args= | grep -c -F -f "$pat"); echo "PSNAMES $n"; ps -eo pid=,args= | grep -F -f "$pat" | cut -c1-200 | head -5; rm -f -- "$pat"; [ "$n" = 0 ]' || { echo "RUN REFUSE: a process names one of the paths, or the box did not answer"; exit 3; }
  ssh -o BatchMode=yes -o ConnectTimeout=12 -o ServerAliveInterval=30 yyz2-c21u08 bash -s -- "$@" < rm1937.sh
  echo "== rc=$? $(TZ=America/Los_Angeles date '+%H:%M:%S PST')"
} 2>&1 | tee -a "removed-$tag.log"
