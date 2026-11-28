#!/bin/bash
# t884: reports each finished cell of chain884 to the project's progress record (obligation o166), then ends
# with the chain. Started with `ttp detach report884 --idle-ok ... --step none`.
G=/home/smarton/fasth3/tt-metal; R=/home/smarton/fasth3/data/t884
seen=""
while :; do
  for c in eros158 hyperflow158 hyperflow243; do
    case " $seen " in *" $c "*) continue;; esac
    if [ -e $R/out/$c/done ]; then
      n=$(wc -l < $R/out/$c/results.jsonl)
      $G/tt-project/harness/bin/ttp progress report result --key t884-$c \
        "t884 device cell $c done: $n clips in $R/out/$c/results.jsonl ($(cat $R/out/$c/done))"
      seen="$seen $c"
    fi
  done
  [ -e $R/chain.done ] && break
  sleep 60
done
echo "[report884] chain done: $(cat $R/chain.done) cells reported:$seen"
