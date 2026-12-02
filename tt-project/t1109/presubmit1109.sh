#!/bin/bash
# presubmit1109.sh <ltx-rt commit> <label>...: put a later label's first job in blx04's queue before the sweep
# reaches it (the 16:55 and 17:10 PST updates). Same spec, job script and submit script as chain1109.sh; on a
# submit the job id goes in the label's chain state as <label>.1, so the chain adopts it and submits nothing twice.
# A refusal (the shared FastH3 queue check in harness/bin/fasth3-blx04-locked-run) is printed and nothing changes.
# Skips a label whose chain has begun (its state file exists).
set -o pipefail
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t1109; P=/home/smarton/fasth3/tt-metal/tt-project
SHA=${1:?commit}; shift
export FH_URGENT_TASK=t1109
now() { TZ=America/Los_Angeles date '+%H:%M PST'; }
place() { tt-device-mcp status 2>/dev/null | awk -v id="$1" '/^QUEUED/ { q = 1; next } /^RECENT/ { q = 0 } q && $2 == id { print $1; f = 1; exit } END { if (!f) print "0 (running or ended)" }'; }
for LABEL in "$@"; do
  N=chain1109-$LABEL
  [ ! -e $D/$N.state ] || { echo "$LABEL: its chain has begun ($N.state exists): left to the chain"; continue; }
  bash $D/run1109.sh "$SHA" $LABEL check || { echo "$LABEL: input check failed, nothing submitted"; continue; }
  spec=$D/spec-$LABEL.txt
  printf 'ID=t1109-%s\nTASK=t1109\nCONFIG=t1109-%s\nTIMEOUT=600\nWORKDIR=%s\nENV=%s\nCMD=bash %s/run1109.sh %s %s\n' \
    $LABEL $LABEL $R $P/t636/env636.yaml $D "$SHA" $LABEL > $spec.tmp && mv $spec.tmp $spec
  rc=0; out=$($D/blx04-submit.sh $spec 2>&1 < /dev/null) || rc=$?
  printf '%s\n' "$out" | tail -4
  id=$(printf '%s\n' "$out" | sed -n 's/^job=\([0-9][0-9]*\).*/\1/p' | head -1)
  if [ -n "$id" ]; then
    printf '%s\tjob\t%s\n' "$LABEL.1" "$id" >> $D/$N.state; sync -- $D/$N.state
    echo "$LABEL: submitted job $id at $(now), place $(place "$id")"
  else
    echo "$LABEL: not submitted (rc=$rc) at $(now)"
  fi
done
