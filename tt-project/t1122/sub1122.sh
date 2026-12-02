#!/bin/bash
# sub1122.sh <chain> <key> <what>: one notify the moment the chain's job <key> (e.g. j6.2) is in blx04's broker: its job id and place
# in line (urgent update of 00:50 PST 12-02: "say its job id and place in a notify"). Reads the chain's state file and the broker's
# status; no device call. Launch: ttp detach sub-<chain> --idle-ok "waits on the blx04 broker" -- bash sub1122.sh <chain> <key> "<what>"
set -u
P=/home/smarton/fasth3/tt-metal/tt-project
D=$P/t1122
N=$1; KEY=$2; WHAT=$3
end=$(($(date +%s) + 36000))
while :; do
  id=$(awk -F'\t' -v k="$KEY" '$1 == k && $2 == "job" { print $3 }' $D/$N.state 2>/dev/null | tail -1)
  [ -n "$id" ] && break
  [ -e $D/$N.done ] && { echo "sub1122 $N: the chain ended with no job $KEY ($(cat $D/$N.done))"; exit 1; }
  [ "$(date +%s)" -ge $end ] && { echo "sub1122 $N: no job $KEY within 10 h; no notify sent"; exit 1; }
  sleep 20
done
place=$(tt-device-mcp status 2>/dev/null | awk -v id="$id" '/^QUEUED/ { q = 1; next } /^RECENT/ { q = 0 } q && $2 == id { print $1; f = 1; exit } END { if (!f) print "0 (running or ended)" }')
text="task #1122: $WHAT is blx04 job $id, submitted $(TZ=America/Los_Angeles date '+%H:%M PST'), place $place in line (600 s, preemptable, one model load)."
echo "$text"
$P/harness/bin/ttp notify --severity normal "$text"
echo "sub1122 $N: notify rc=$?"
