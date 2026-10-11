#!/bin/bash
# t388 (non-device setup, runs on blx03): copy the FastH3 weights and converted DiT cache to blx01 /var/tmp/fasth3.
# Writes "T388_DRIVER_DONE copy <rc>" to /var/tmp/fasth3/t388/driver.log at the end.
set -eo pipefail
F=/var/tmp/fasth3; T=$F/t388; L=$T/${T388_LOG:-driver.log}
trap 'rc=$?; echo "$(date -u +%FT%TZ) T388_DRIVER_DONE copy $rc" >> $L' EXIT
SSHO="ssh -o BatchMode=yes -o ConnectTimeout=20 -o UserKnownHostsFile=$T/known_hosts -o StrictHostKeyChecking=yes"
log() { echo "$(date -u +%FT%TZ) $*" >> $L; }
# Stop if blx01 /var/tmp could not hold the copy plus a 100 GB margin.
need=$(du -scxBG $F/models/MiniMax-H3 $F/cache/dit-h3hf | tail -1 | cut -f1 | tr -dc 0-9)
free=$($SSHO g15blx01 "df -BG --output=avail /var/tmp | tail -1" | tr -dc 0-9)
# A resumed copy only needs room for what is not on blx01 yet.
have=$($SSHO g15blx01 "du -scxBG $F/models/MiniMax-H3 $F/cache/dit-h3hf 2>/dev/null | tail -1" | cut -f1 | tr -dc 0-9)
need=$((need - ${have:-0}))
log "need ${need}G more, blx01 /var/tmp free ${free}G"
[ "$free" -ge $((need + 100)) ] || { log "not enough room on blx01"; exit 5; }
for src in models/MiniMax-H3 models/hyperflow models/lightx2v-h3-turbo cache/dit-h3hf; do
  log "rsync $src start"
  # Throttled (#311): the unthrottled copy saturated blx01 md0 and stalled its broker.
  ionice -c3 nice -n19 rsync -a --partial --bwlimit=100M --rsync-path="ionice -c3 nice -n19 rsync" -e "$SSHO" $F/$src g15blx01:$F/$(dirname $src)/
  log "rsync $src rc=$?"
done
# Verify byte totals match on both sides.
for src in models/MiniMax-H3 models/hyperflow models/lightx2v-h3-turbo cache/dit-h3hf; do
  a=$(du -sxb $F/$src | cut -f1); b=$($SSHO g15blx01 "ionice -c3 nice -n19 du -sxb $F/$src" | cut -f1)
  log "verify $src local=$a blx01=$b"; [ "$a" = "$b" ]
done
log "blx01 after: $($SSHO g15blx01 'df -h /var/tmp | tail -1')"
