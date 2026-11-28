#!/bin/bash
# t893: model-free progress reports while the job chain and the post-processing run (ttp detach watch893 --idle-ok ...).
# Every 5 minutes: when new clips or new VBench score logs are on disk, one `ttp progress report result`, which keeps
# the obligation this task owns on time during the wait. Ends once post893.sh wrote its end marker, or after 12 h.
G=/home/smarton/fasth3/tt-metal; R=/home/smarton/fasth3/data/t893
last=-1; end=$(( $(date +%s) + 12 * 3600 ))
while [ ! -e $R/post.done ] && [ "$(date +%s)" -lt $end ]; do
  clips=$(ls $R/out/*/*.mp4 2>/dev/null | wc -l); scores=$(grep -l '^VB ' $R/vb/*.log 2>/dev/null | wc -l)
  n=$((clips + scores))
  if [ $last -ge 0 ] && [ $n -gt $last ]; then
    $G/tt-project/harness/bin/ttp progress report result "t893: $clips of 60 new clips on disk, $scores of 240 score logs"
  fi
  last=$n
  sleep 300
done
