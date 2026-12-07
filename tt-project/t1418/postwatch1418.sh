#!/bin/bash
# Task 1418: runs the CPU post step (post1418.sh) after each ended job of the chains (a new id in a.ran / c.ran) and
# once more when go1418.sh has ended (go.done); writes post.<jobs ended>.done per round and post.final.done at the end.
# It measures and exports only; no row is quoted from it before the looks.
D=$(cd "$(dirname "$0")" && pwd)
seen=0
while :; do
  cur=$(cat $D/a.ran $D/c.ran 2>/dev/null | sort -u | grep -c . || true); cur=${cur:-0}
  fin=0; [ -e $D/go.done ] && fin=1
  if [ "$cur" -gt "$seen" ] || [ $fin = 1 ]; then
    bash $D/post1418.sh > $D/post.last.log 2>&1
    seen=$cur
    echo "$(TZ=America/Los_Angeles date '+%H:%M PST') jobs=$cur $(tail -1 $D/post.last.log)" > $D/post.$cur.tmp && mv $D/post.$cur.tmp $D/post.$cur.done
    ttp progress report result --key "post.$cur" "post step after $cur ended jobs: $(tail -1 $D/post.last.log | cut -c1-200)" > /dev/null 2>&1 || true
  fi
  if [ $fin = 1 ]; then cp $D/post.$cur.done $D/post.final.tmp && mv $D/post.final.tmp $D/post.final.done; break; fi
  sleep 60
done
