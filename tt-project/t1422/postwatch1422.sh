#!/bin/bash
# t1422 post watch: runs the CPU post step (post1422.sh: exports, diff videos, measures, crops, table) when a chain
# of chains1422.sh ends (srv, v1n, off) and once more at all.done, then exits. Measures and exports only: no row is
# quoted from it before the looks at the crops and diff videos.
#   ttp detach postwatch1422 --idle-ok "waits on the blx04 broker" -- bash tt-project/t1422/postwatch1422.sh [chain names]
T=/home/smarton/fasth3/tt-metal/tt-project; D=$T/t1422; R=/home/smarton/fasth3/private/fast-vs-full
CHAINS=${*:-srv v1n off}; END=${T1422_END:-all}
mkdir -p $R/log
step() {  # step <stage>
  bash $D/post1422.sh > $R/log/post-$1.out 2>&1
  n=$(ls $R/clips 2>/dev/null | grep -c -- '-raw.mp4$')
  TZ=America/Los_Angeles date '+%F %T %Z' > $R/log/post-$1.done
  $T/harness/bin/ttp progress report result --key "post.$1" "task #1422 post step after $1: $n clips exported and measured under $R (TABLE.txt); rows are quoted only after the looks" > /dev/null 2>&1 || true
}
while :; do
  for N in $CHAINS; do
    if [ -e $D/$N.done ] && [ ! -e $R/log/post-$N.done ]; then step $N; fi
  done
  if [ -e $D/$END.done ]; then step $END; exit 0; fi
  sleep 60
done
