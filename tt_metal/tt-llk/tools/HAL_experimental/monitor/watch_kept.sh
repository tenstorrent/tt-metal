#!/usr/bin/env bash
# Exits with a message as soon as any watched arm logs a new kept change (so the page can be regenerated and republished).
# Usage: watch_kept.sh <arm dir>...   State: <arm dir>/.kept_seen (count of kept records already handled).
while true; do
  for A in "$@"; do
    n=$(grep -c '"result": *"kept"' "$A/log.jsonl" 2>/dev/null || echo 0)
    seen=$(cat "$A/.kept_seen" 2>/dev/null || echo "$n")
    [[ -e $A/.kept_seen ]] || echo "$n" > "$A/.kept_seen"
    if (( n > seen )); then echo "$n" > "$A/.kept_seen"; echo "KEPT $A: $((n - seen)) new kept change(s), now $n"; exit 0; fi
  done
  sleep 30
done
