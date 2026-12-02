#!/bin/bash
# preretry1109.sh <ltx-rt commit> <label>...: the 17:39 PST update of 2026-12-01. Once a minute, for at most 60
# minutes, tries to put the first job of each later label in blx04's queue through presubmit1109.sh, which records
# the id as <label>.1 in the label's chain state, where chain1109.sh adopts it (one job a strength, none twice).
# Labels are given in sweep order. A label is tried only while it has no chain state (so neither the chain nor an
# earlier try has it) and the label before it has its job queued, or running for less than 150 s: a job needs
# 195 s for the load alone and a try takes about 35 s, so the sweep cannot start the label's own chain during a
# try. Later than that the label is left to its chain, which retries its submit once a minute by itself.
# Ends when every label has a chain state, or after 60 minutes with a note. Stops and reorders nothing.
set -o pipefail
D=$(cd "$(dirname "$0")" && pwd)
SHA=${1:?commit}; shift; LABELS=("$@"); [ ${#LABELS[@]} -ge 2 ] || { echo "preretry: give the labels in sweep order"; exit 2; }
END=$(($(date +%s) + 3600))
now() { TZ=America/Los_Angeles date '+%H:%M:%S PST'; }
jobstate() {  # <job id>: queued | running <seconds> | gone (also when the broker does not answer)
  tt-device-mcp status 2> /dev/null | awk -v id="$1" '
    /^RUNNING/ { sec = "r"; next } /^QUEUED/ { sec = "q"; next } /^RECENT/ { sec = "" }
    sec == "q" && $2 == id { print "queued"; f = 1; exit }
    sec == "r" && $1 == id {
      t = 0
      for (i = 2; i <= NF; i++) if ($i ~ /^([0-9]+h)?([0-9]+m)?[0-9]+s$/) {
        s = $i; h = 0; m = 0
        if (s ~ /h/) { h = s; sub(/h.*/, "", h); sub(/^[0-9]+h/, "", s) }
        if (s ~ /m/) { m = s; sub(/m.*/, "", m); sub(/^[0-9]+m/, "", s) }
        sub(/s$/, "", s); t = h * 3600 + m * 60 + s; break
      }
      print "running " t; f = 1; exit
    }
    END { if (!f) print "gone" }'
}
echo "preretry: start $(now), labels ${LABELS[*]}, until $(TZ=America/Los_Angeles date -d @$END '+%H:%M PST')"
while :; do
  t0=$(date +%s); left=0
  for ((i = 1; i < ${#LABELS[@]}; i++)); do
    L=${LABELS[i]}; prev=${LABELS[i - 1]}
    [ ! -e $D/chain1109-$L.state ] || continue
    left=$((left + 1))
    last=$(tail -1 $D/chain1109-$prev.state 2> /dev/null)
    [ "$(printf '%s' "$last" | cut -f2)" = job ] && [ ! -e $D/chain1109-$prev.jobs ] || { echo "$(now) $L: waits ($prev has no job in the queue, or its jobs are over)"; break; }
    id=$(printf '%s' "$last" | cut -f3); st=$(jobstate "$id")
    case $st in
    queued) ;;
    running\ *) [ "${st#running }" -lt 150 ] || { echo "$(now) $L: left to its chain ($prev job $id runs since ${st#running } s)"; break; } ;;
    *) echo "$(now) $L: waits ($prev job $id is $st)"; break ;;
    esac
    out=$(bash $D/presubmit1109.sh "$SHA" "$L" 2>&1 < /dev/null); printf '%s\n' "$out" | tail -3
    line=$(printf '%s\n' "$out" | grep -m1 "^$L: submitted job ") || { break; }
    ttp note "task #1109 sweep: blx04 job ${line#*submitted job } ($L, ltx-rt ${SHA:0:12}), 600 s preemptable, sent ahead by the retry; its chain adopts it" || true
    break  # one try a minute
  done
  [ $left -gt 0 ] || { echo "preretry: every label has its chain state $(now): done"; exit 0; }
  if [ "$(date +%s)" -ge $END ]; then
    miss=; for L in "${LABELS[@]:1}"; do [ -e $D/chain1109-$L.state ] || miss="$miss $L"; done
    ttp note "task #1109 sweep: the 60-minute retry ended $(now) with no job sent ahead for$miss; each is left to its chain, which submits it when the sweep reaches it" || true
    echo "preretry: gave up $(now):$miss"; exit 0
  fi
  el=$(($(date +%s) - t0)); [ $el -ge 55 ] || sleep $((60 - el))
done
