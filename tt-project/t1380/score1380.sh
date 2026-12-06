#!/usr/bin/env bash
# score1380.sh (task 1380): VBench rows of the raw exports post1380.sh made and of TT Console's three clips (as
# delivered), only through harness/bin/fasth3-score --list (4 places on blx04; more than 4 clips go to exabox by
# themselves when its connection is up). Fast dimensions for every clip, motion_smoothness for the tree-request and
# text-only clips. It scores what is exported now, waits for the post step that runs beside it (post.done, at most
# 30 minutes) and scores what that added. Logs: <result folder>/vb/<clip>.<fast|ms>.log, each with one `VB {json}` line.
# Launch: ttp detach t1380score --idle-ok "waits on scoring places" --results '<result folder>/vb/*.log' -- bash score1380.sh
set -u
P=/home/smarton/fasth3/tt-metal/tt-project
R=/home/smarton/fasth3/private/blur-textonly/t10
B1=/home/smarton/chat-run/cb/b1
FAST=subject_consistency,background_consistency,imaging_quality
mkdir -p $R/vb
mk() {
  : > $R/vb/list.tmp
  for s in 42 43 44; do
    for a in srv-ex4-10-tree srv-ex4-10-text full-ex4-10-text; do
      # the raw export counts once the last export of the clip (as served, sharpened) is on disk
      c=$R/clips/$a-s$s-raw.mp4; [ -s $c ] && [ -s $R/clips/$a-s$s-as8-sharp.mp4 ] || continue
      echo "$c $a-s$s $FAST $R/vb/$a-s$s.fast.log" >> $R/vb/list.tmp
    done
    c=$B1/ttc-s$s.mp4; [ -s $c ] && echo "$c ttc-s$s $FAST $R/vb/ttc-s$s.fast.log" >> $R/vb/list.tmp
  done
  for s in 42 43 44; do for a in srv-ex4-10-tree srv-ex4-10-text; do
    c=$R/clips/$a-s$s-raw.mp4; [ -s $c ] && echo "$c $a-s$s motion_smoothness $R/vb/$a-s$s.ms.log" >> $R/vb/list.tmp
  done; done
  mv $R/vb/list.tmp $R/vb/list.txt
}
mk
echo "SCORE1380: $(wc -l < $R/vb/list.txt) rows, $(TZ=America/Los_Angeles date '+%H:%M PST')"
$P/harness/bin/fasth3-score --list $R/vb/list.txt; rc1=$?
n=0; while [ ! -e $R/post.done ] && [ $n -lt 60 ]; do n=$((n + 1)); sleep 30; done
mk
echo "SCORE1380: second pass, $(wc -l < $R/vb/list.txt) rows, $(TZ=America/Los_Angeles date '+%H:%M PST')"
$P/harness/bin/fasth3-score --list $R/vb/list.txt; rc2=$?
echo "SCORE1380: done rc $rc1 $rc2, $(grep -l '^VB \|VB {' $R/vb/*.log 2>/dev/null | wc -l) logs with a VB line, $(TZ=America/Los_Angeles date '+%H:%M PST')"
touch $R/vb/score.done
exit $rc2
