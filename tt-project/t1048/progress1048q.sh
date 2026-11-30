#!/bin/bash
# t1048: records o278 progress with the chain's last result line every 85 min while chain1048q runs (the chain itself
# records it only when it submits and when it scores). Ends with the chain, or after 4 h.
#   ttp detach prog1048q --idle-ok "waits on the blx04 broker" -- bash progress1048q.sh
D=$(cd "$(dirname "$0")" && pwd)
DEST=/home/smarton/fasth3/private/dense-parity-v1t/slow-camera-switches/qkv-confirm
end=$(( $(date +%s) + 14400 ))
while [ ! -e $D/chain1048q.done ] && [ "$(date +%s)" -lt $end ]; do
  sleep 5100
  [ ! -e $D/chain1048q.done ] || break
  ttp obligation progress o278 "t1048 QKV confirm chain running $(TZ=America/Los_Angeles date '+%H:%M PST'): last line of chain1048q.results: $(tail -1 $D/chain1048q.results | cut -c1-400); clips measured so far: $(grep -c . $DEST/shimmer.jsonl 2>/dev/null)" || true
done
echo "progress loop ends $(TZ=America/Los_Angeles date '+%H:%M PST')"
