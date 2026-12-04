#!/bin/bash
# Pre-pull SWE-bench Verified instance images. Usage: pull_images.sh {short|swe100|swe10} [parallel=4]
# Refuses to pull when free disk on /var/lib/docker is below MIN_FREE_GB (default 300).
set -u
WHICH=${1:-short}; PAR=${2:-4}; MIN=${MIN_FREE_GB:-300}
DIR=$(cd "$(dirname "$0")" && pwd)
PY=${PY:-/home/ubuntu/bringup/eval_env/bin/python}
LOG=/home/ubuntu/bringup/evals/swe/pull_$WHICH.log
$PY -c "
import sys; sys.path.insert(0,'$DIR')
from tasks_util import *
for i in swe_ids('$WHICH'): print(swe_image(i))" > /tmp/pull_list_$WHICH.txt
pull1() {
  free=$(df --output=avail -BG /var/lib/docker | tail -1 | tr -dc 0-9)
  if [ "$free" -lt "$MIN" ]; then echo "SKIP $1 free=${free}G < $MIN" ; return; fi
  for t in 1 2 3; do docker pull -q "$1" >/dev/null 2>&1 && { echo "OK $1"; return; }; sleep 5; done
  echo "FAIL $1"
}
export -f pull1; export MIN
cat /tmp/pull_list_$WHICH.txt | xargs -P "$PAR" -I{} bash -c 'pull1 {}' | tee -a "$LOG"
