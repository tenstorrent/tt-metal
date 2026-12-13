#!/usr/bin/env bash
# task 1736, project host: the forwards sweep of message id 5176 (the owner's agent, 01:00 PST 12-13). First+last
# picture, same noise, stock in the same job: the author's Sol setting on forwards 3-6, 4-6 and 5-6 (the others dense),
# job g at tau 1.25 and job h at tau 1.0, seeds 42, 43, 44 for each arm (seed 42 first). Then the seconds rows, the rule
# table of each arm against the same-noise stock clips (in place on the lane, videos left there), the pairs and the look
# folder. Run detached; markers SW1736_<STEP>. A run again resumes: a re-sent job renders only missing clips, the rows
# jobs adopt.
set -u
P=/home/smarton/fasth3/tt-metal/tt-project; T=$P/t1736; D=/home/smarton/fasth3/data/flash-sol
FL=ex4s-n243-f6-e
say() { echo "$(TZ=America/Los_Angeles date '+%H:%M:%S PST') sw1736: $*"; }
cd /home/smarton/fasth3/tt-metal || exit 2
mkdir -p $D/post
job() {      # <tag> <stock repeat> <arm> <arm> <arm>: rc 75 (lane busy) waits a minute, rc 7 (arm not started) sends again
  local tag=$1 r=$2 rc=75 try plan; shift 2
  plan="stock=w$FL-s44-$r,$FL-s42-$r"
  for a in "$@"; do plan="$plan $a=w$FL-s44-$r,$FL-s42,$FL-s43,$FL-s44"; done
  for try in 1 2 3 4 5 6 7 8; do
    bash $T/send1736.sh $tag 570 $plan > $D/post/sw-job-$tag-$try.out 2>&1; rc=$?
    say "job $tag try $try rc=$rc"
    case $rc in 75) sleep 60 ;; 7) : ;; *) break ;; esac
  done
  return $rc
}
job g r5 sol36 sol46 sol56; g=$?; say "SW1736_JOB_G rc=$g"
[ $g -eq 0 ] && { bash $T/fetch1736.sh stock sol36 sol46 sol56 > $D/post/sw-fetch-g.out 2>&1; say "SW1736_FETCH_G rc=$?"; }
job h r6 sol36t10 sol46t10 sol56t10; h=$?; say "SW1736_JOB_H rc=$h"
[ $h -eq 0 ] && { bash $T/fetch1736.sh stock sol36t10 sol46t10 sol56t10 > $D/post/sw-fetch-h.out 2>&1; say "SW1736_FETCH_H rc=$?"; }
python3 -I $T/rows1736.py > $D/post/after-rows-sweep.txt 2>&1; say "SW1736_SECONDS rc=$?"
ARMS=; [ $g -eq 0 ] && ARMS="sol36 sol46 sol56"; [ $h -eq 0 ] && ARMS="$ARMS sol36t10 sol46t10 sol56t10"
(            # the pairs, on the project host's CPUs while the tables run on the lane
  for a in $ARMS; do
    case $a in sol36*) f=3 ;; sol46*) f=4 ;; *) f=5 ;; esac
    case $a in *t10) tau=1.0 ;; *) tau=1.25 ;; esac
    for s in 42 43 44; do
      $P/harness/bin/fasth3-cpu bash $T/pairfl1736.sh $a $FL $s "Sol on forwards $f-6, tau $tau" pair-A-stock-vs-sweep-sol-forwards-$f-6-tau-$tau-first-last-s$s > $D/post/sw-pair-$a-$s.out 2>&1
      say "pair $a s$s rc=$?"
    done
  done; say "SW1736_PAIRS_END"
) &
touch $D/rows1700/NOVID
for a in $ARMS; do
  PIC1736_NOVB=1 bash $T/pic1736.sh $a $FL > $D/post/sw-pic-$a-fl.out 2>&1; r=$?
  say "SW1736_TABLE $a rc=$r: $(grep -m1 'PIC1736_RULE' $D/post/sw-pic-$a-fl.out | cut -c1-200)"
done
rm -f $D/rows1700/NOVID
wait
python3 -I $T/look1736.py > $D/post/sw-look.out 2>&1; say "SW1736_LOOK rc=$?: $(tail -n 1 $D/post/sw-look.out | cut -c1-160)"
say "SW1736_END g=$g h=$h"
