#!/bin/bash
# task 1937: one batch of single-file removals on yyz2-c21u08. usage: run-rmfiles.sh <tag> <local list of abs paths>
# log: tt-project/t1937/removed-<tag>.log
set -u
cd "$(dirname "$0")" || exit 1
tag=${1:?tag}; list=${2:?list}
[[ "$tag" =~ ^[A-Za-z0-9._-]+$ ]] || { echo "bad tag"; exit 2; }
[ -s "$list" ] || { echo "empty list"; exit 2; }
R=/mnt/raid/smarton/fasth3-c21u08/tmp/rmlist1937-$tag
S="ssh -o BatchMode=yes -o ConnectTimeout=12 -o ServerAliveInterval=30 yyz2-c21u08"
{
  echo "== $(TZ=America/Los_Angeles date '+%Y-%m-%d %H:%M:%S PST') file batch $tag: $(grep -c . "$list") paths of $list"
  timeout 60 $S "umask 077; cat > $R && n=\$(ps -eo args= | grep -c -F -f $R); echo \"PSNAMES \$n\"; [ \"\$n\" = 0 ]" < "$list" || { echo "RUN REFUSE: a process names one of the paths, or the box did not answer"; exit 3; }
  $S bash -s -- "$R" < rmfiles1937.sh
  echo "== rc=$? $(TZ=America/Los_Angeles date '+%H:%M:%S PST')"
} 2>&1 | tee -a "removed-$tag.log"
