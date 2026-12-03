#!/bin/bash
# t1206: append one line to tt-project/t1147/deleted.log for a delete already made. Deletes nothing.
# Usage: log1206.sh <check file of check1206.sh> <deleted path> <delete time PST, date and time> \
#        <free M before> <time before> <free M after> <time after> <why>
L=/home/smarton/fasth3/tt-metal/tt-project/t1147/deleted.log
C=${1:?}; T=${2:?}; W=${3:?}; B=${4:?}; TB=${5:?}; A=${6:?}; TA=${7:?}; Y=${8:?}
[ -e "$T" ] && { echo "log1206: $T still exists"; exit 2; }
grep -q "^CHECK ok: $T\$" "$C" || { echo "log1206: $C has no ok line for $T"; exit 2; }
du=$(sed -n 's/^du: \([0-9]*\)M; files \([0-9]*\); hard-linked files \([0-9]*\)$/\1 \2 \3/p' "$C")
set -- $du; m=$1; f=$2; h=$3
bt=$(sed -n 's/^btrfs (total exclusive shared, bytes): *\([0-9]*\) *\([0-9]*\) *\([0-9]*\) .*/\1 \2 \3/p' "$C")
set -- $bt; ex=$2; sh=$3
[ -n "$m" ] && [ -n "$ex" ] || { echo "log1206: sizes not found in $C"; exit 2; }
g() { awk -v v="$1" -v d="$2" 'BEGIN{printf "%.1f", v/d}'; }
printf '%s PST\t%s G by du (%s files, %s hard-linked; btrfs Exclusive %s G: on disk only here; %s G shared with reflink copies)\t%s\t%s; /home free %s G before, %s G after (df at %s and %s PST)\n' \
  "$W" "$(g "$m" 1024)" "$f" "$h" "$(g "$ex" 1073741824)" "$(g "$sh" 1073741824)" "$T" "$Y" "$(g "$B" 1024)" "$(g "$A" 1024)" "$TB" "$TA" >> "$L"
tail -1 "$L" | cut -c1-400
