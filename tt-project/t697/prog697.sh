#!/bin/bash
# t697: model-free progress for order o80 while chain697 waits on the blx06 broker: one obligation
# progress line and one note per new line of chain697.results. Ends with the chain, or after 12 h.
D=$(cd "$(dirname "$0")" && pwd); RES=$D/chain697.results; SEEN=$D/prog697.seen
n=$(cat "$SEEN" 2>/dev/null || echo 0)
while [ $SECONDS -lt 43200 ]; do
  m=$(wc -l < "$RES" 2>/dev/null || echo 0)
  while [ "$n" -lt "$m" ]; do
    n=$((n + 1)); line=$(sed -n "${n}p" "$RES" | cut -d' ' -f4-)
    ttp obligation progress o80 "t697 chain697: $line" >/dev/null 2>&1
    ttp note "t697 chain697: $line" >/dev/null 2>&1
    echo "$n" > "$SEEN"
  done
  [ -e "$D/chain697.done" ] && [ "$n" -ge "$(wc -l < "$RES")" ] && exit 0
  sleep 120
done
