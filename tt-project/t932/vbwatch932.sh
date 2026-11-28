#!/bin/bash
# t932: reports each newly scored 6 s clip of out/f158/vb4.list as progress (obligations o174, o93) while the scoring
# list vb158r runs. Starts no scoring itself; ends when vb158r's rc file exists, or after 12 h.
# Launch: ttp detach --step none --idle-ok "waits on the scoring list vb158r" vbwatch158 -- bash <this> <vb158r rc file>
RC=${1:?rc file of the scoring job}; O=/home/smarton/fasth3/data/t932/out/f158; S=$O/vbwatch.seen
END=$(($(date +%s) + 43200)); touch $S
report() {
  local clip tag dims log
  while read -r clip tag dims log; do
    grep -qxF "$tag" $S && continue
    grep -aq '^VB ' "$log" 2>/dev/null || continue
    ttp progress report result --key "t932-vb158-$tag" "6 s clip $tag scored: $(grep -a -m1 '^VB ' "$log" | cut -c1-200)" || true
    echo "$tag" >> $S
  done < $O/vb4.list
}
while [ ! -e "$RC" ] && [ "$(date +%s)" -lt $END ]; do report; sleep 120; done
report
