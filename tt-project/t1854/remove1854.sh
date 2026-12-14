#!/bin/bash
# Task 1854: remove result folders of done tasks from yyz2-d35u02, one helper call per folder, stop at the first
# folder that is not removed. usage: remove1854.sh <name> [<name> ...]   name: t1736 | t1812 | out/<arm>
# Only after both copies ended 0 and precheck1854.sh printed "PRECHECK: pass" (precheck.out).
set -u
cd "$(dirname "$0")"
R=/home/smarton/fasth3/tt-metal/tt-project/state/runs/7232
L=/mnt/raid/smarton/fasth3-d35u02
[ "$(cat $R/copy-mid.rc 2>/dev/null)" = 0 ] && [ "$(cat $R/copy-extra.rc 2>/dev/null)" = 0 ] || { echo "STOP: a copy has not ended 0"; exit 1; }
[ "$(tail -1 precheck.out 2>/dev/null)" = "PRECHECK: pass" ] || { echo "STOP: precheck.out does not end with pass"; exit 1; }
for n in "$@"; do
  case "$n" in
    t1736) f="ALLOW_LINKS=1";; t1812) f="ALLOW_HL=1";;
    out/*) grep -qx "d	[0-9]*	[0-9]*	$n	" box-manifest.tsv || { echo "STOP: $n is not a folder of the manifest"; exit 1; }; f="";;
    *) echo "STOP: $n is not on the list"; exit 1;;
  esac
  o="remove-$(echo "$n" | tr '/' '_').out"
  if grep "^REMOVED: $L/$n " "$o" 2>/dev/null | grep -qv 'rm rc=[1-9]'; then echo "$n: removed in an earlier try"; continue; fi
  ttp lock --cpu yyz2-d35u02 -- ../t1849/run1849.sh remove "$L/$n" $f > "$o" 2>&1 < /dev/null; rc=$?
  if grep "^REMOVED: $L/$n " "$o" | grep -qv 'rm rc=[1-9]'; then echo "$n: $(grep '^REMOVED:' "$o" | sed 's/.*(\(.*\))/\1/'), $(grep '^avail after' "$o")"
  elif grep -q "^GONE: $L/$n\$" "$o"; then echo "$n: already gone"
  else echo "STOP: $n not removed (rc $rc): $(grep -E 'VERDICT|REFUSE|IN USE|REMOVE:' "$o" | head -3 | tr '\n' ' ')"; exit 1; fi
done
