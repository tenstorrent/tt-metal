#!/bin/bash
# task 1420 (one ssh, read-only on exabox): picks the node for the render. The first line of exabox/nodes-allowed that is
# idle and undrained in the partition (exabox/part, else bh_wan_machines) and that the toolkit's own read-only check
# (fh-submit.sh --check, as a reference render) calls usable now. Writes it to <data>/exabox-state/node and prints
# "picked <node>"; exit 1 with the reasons when there is none; exit 255 when exabox is not reached.   pick1420.sh [--dry]
set -uo pipefail
R=/home/smarton/fasth3/tt-metal; E=$R/tt-project/t1420/exabox; X=$R/tt-project/harness/bin/fasth3-exabox-conn
ST=/home/smarton/fasth3/data/t1420/exabox-state; mkdir -p "$ST"
PART=$(cat "$E/part" 2> /dev/null); PART=${PART:-bh_wan_machines}
nodes=$(grep -v '^#' "$E/nodes-allowed" | paste -sd,)
out=$(timeout 120 "$X" ssh 'bash -s' <<S
sinfo -h -N -n $nodes -p $PART -o '%N|%T' | sort -u | sed 's/^/state /'
for n in \$(sinfo -h -N -n $nodes -p $PART -o '%N|%T' | awk -F'|' '\$2 == "idle" { print \$1 }' | sort -u); do
  bash /data/smarton/fasth3/bin/fh-submit.sh --check --mode cpu --ref-render --node \$n --part $PART --time 480 --name t1420-s44 2>&1 | grep "^\$n:" | head -1 | cut -c1-300 | sed 's/^/check /'
done
echo READ_OK
S
) || { echo "exabox not reached"; exit 255; }
grep -q READ_OK <<< "$out" || { echo "exabox read incomplete"; exit 255; }
for n in $(grep -v '^#' "$E/nodes-allowed"); do
  if grep -qx "check $n: usable now" <<< "$out"; then
    [ "${1:-}" = --dry ] || { echo "$n" > "$ST/node.new" && mv "$ST/node.new" "$ST/node"; }
    echo "picked $n (idle in $PART, the toolkit's check: usable now)"; exit 0
  fi
done
echo "no node of exabox/nodes-allowed is idle and usable in $PART now:"; grep -E '^(state|check) ' <<< "$out" | cut -c1-200 | head -20
exit 1
