#!/bin/bash
# FastH3 task 1486: the cells' small result files and the lane's per-job logs from yyz2-d35u08 back to blx04.
#   bash tt-project/t1486/fetch1486.sh          (from the project root; chain1486.sh runs it after every job)
# Two rsync pulls in the lane's form: under `ttp lock --shared`, with a time limit of at most 280 s, and started
# only when they end before the next minute of the hour that ends in 7 (no ssh in minutes ending 7, 8 or 9):
#   BOX:/mnt/raid/smarton/fasth3-dev1452/out/t1486/ (author, port, prof)  ->  /home/smarton/fasth3/data/t1486/box/
#     only ops.csv, *.json, *.jsonl, *.txt and *.log; never *.mp4, *.npy, *.pt, home/, tmp/ or any other kind of
#     file (the link carries about 0.5 MB/s)
#   BOX:/mnt/raid/smarton/fasth3-dev1452/jobs/_run/q86*/{log,rc}          ->  /home/smarton/fasth3/data/t1486/box/_run/
# Read only on the box: nothing is deleted there, and nothing here. A copy cut by its time limit goes on at the next
# call (--partial).
# Exit 0: copied, or a folder is not on the box yet; 5: a copy failed or was cut (run it again); 2: no folder here.
set -uo pipefail
R=/home/smarton/fasth3/tt-metal; cd $R || exit 2
A=yyz2-d35u08; T=/mnt/raid/smarton/fasth3-dev1452; L=/home/smarton/fasth3/data/t1486/box
SSH="$R/tt-project/harness/bin/ssh -o BatchMode=yes -o ConnectTimeout=15"
mkdir -p $L/_run || exit 2
bad=0
pull() {  # NAME SOURCE-ON-THE-BOX DEST FILTER...
  local name=$1 src=$2 dst=$3 m s left n out rc
  shift 3
  # the seconds left before the next minute ending in 7: wait while they are under 60 (so also in minutes 7, 8, 9)
  while m=$(date +%M); s=$(date +%S); left=$((418 - (10#$m % 10) * 60 - 10#$s)); [ $left -lt 60 ]; do sleep 15; done
  n=$((left - 30)); [ $n -le 280 ] || n=280   # 30 s are kept for the wait on the box lock
  out=$(tt-project/harness/bin/ttp lock --shared --timeout 30 $A -- timeout $n rsync -a --partial -m -e "$SSH" "$@" "$A:$src" "$dst" 2>&1 < /dev/null)
  rc=$?
  case $rc in
    0) echo "fetch1486: $name: copied" ;;
    23 | 24)
      if echo "$out" | grep -q 'No such file or directory'; then echo "fetch1486: $name: not on the box yet"
      else echo "fetch1486: $name: some files were not copied (rsync rc $rc): $(echo "$out" | tail -n 2 | tr '\n' ' ' | cut -c1-200)"; bad=1; fi ;;
    *) echo "fetch1486: $name: the copy failed or was cut (rc $rc; 124 the time limit, 75 the box lock is busy): $(echo "$out" | tail -n 2 | tr '\n' ' ' | cut -c1-200)"; bad=1 ;;
  esac
}
pull out/t1486 $T/out/t1486/ $L/ \
  --exclude='home/' --exclude='tmp/' --exclude='*.mp4' --exclude='*.npy' --exclude='*.pt' \
  --include='*/' --include='ops.csv' --include='*.json' --include='*.jsonl' --include='*.txt' --include='*.log' --exclude='*'
pull 'jobs/_run/q86*' $T/jobs/_run/ $L/_run/ \
  --include='/q86*/' --include='/q86*/log' --include='/q86*/rc' --exclude='*'
echo "fetch1486 $(TZ=America/Los_Angeles date '+%H:%M PST %m-%d'): $(find $L -type f | wc -l) files, $(du -sh $L | cut -f1) under $L$([ $bad = 0 ] || echo '; a copy failed or was cut: run it again')"
[ $bad = 0 ] || exit 5
exit 0
