#!/bin/bash
# relay1895a.sh FROM "SCENE[:TO] ...": on the project host (a light job: ssh looks and two 53 MB copies). Waits (one
# look every 30 s, at most 2 h) until text1895a.sh on box FROM made each scene's text state, pulls it into the data
# folder (stage1895a.sh pull, checked against the box's sha256) and sends it to box TO (stage1895a.sh seed).
# Run 7447: relay1895a.sh yyz2-d30u08 "ex2 ex5:yyz2-c31u02"
set -uo pipefail
R=/home/smarton/fasth3/tt-metal; X=$R/tt-project/t1895/author; D=/home/smarton/fasth3/data/t1895-author
T=/mnt/raid/smarton/fasth3-t1895; SSH="ssh -n -o BatchMode=yes -o ConnectTimeout=12"
F=${1:?box that makes the text states}; LIST=${2:?"scene[:to] ..."}
say() { echo "[relay1895a $(date -u +%FT%TZ)] $*"; }
left=$LIST; n=0; bad=0
while [ -n "${left// /}" ]; do
  next=
  for p in $left; do
    s=${p%%:*}; to=; case $p in *:*) to=${p##*:} ;; esac
    if timeout 30 $SSH $F "test -e $T/made/text-$s/TEXT-DONE && test -e $T/SEED-$s.sha256"; then
      bash $X/stage1895a.sh pull $F text-$s && say "text state $s: $(sha256sum $D/text-$s/text-state.pt | cut -c1-64)" || { say "pull of text-$s failed"; bad=1; continue; }
      [ -z "$to" ] || bash $X/stage1895a.sh seed $to $s || { say "send of $s to $to failed"; bad=1; }
    else next="$next $p"; fi
  done
  left=$next; [ -n "${left// /}" ] || break
  n=$((n + 1)); [ $n -gt 240 ] && { say "STOP: after 2 h still waiting for:$left"; exit 6; }
  sleep 30
done
say "RELAY-DONE (failures: $bad)"; exit $bad
