#!/bin/bash
# oblig1185.sh <chain rc file>: while task 1185's chain runs, records progress on obligations o413 and o440 about
# every 100 minutes (the coordinator's update of 18:48 PST 12-02 asks for one at least every 2 h), with the run's
# files as the evidence. Model-free, reads only, signals nothing; ends once the chain's rc file exists or after 16 h.
# Launch: ttp detach oblig1185 --idle-ok "sleeps between progress records" -- tt-project/t1185/oblig1185.sh <rc file>
set -u
RC=$1
ROOT=/home/smarton/fasth3/tt-metal; D=/home/smarton/fasth3/data/t1185
RULE=/home/smarton/fasth3/private/hyperflow-8fwd/RULE-SIZE-LENGTH.txt
now() { TZ=America/Los_Angeles date '+%m-%d %H:%M PST'; }
count() { local n; n=$(grep -c '"stage": "forward"' "$D/$1/progress.jsonl" 2>/dev/null); echo "${n:-0}"; }
sizing() {
  if [ -f "$D/SIZING.json" ]; then
    /usr/bin/python3 -I -c 'import json, sys
j = json.load(open(sys.argv[1]))
print("sizing verdict %s, forward 1 %s s" % (j.get("verdict"), j.get("forward_1_s", "over %s" % j.get("forward_1_s_at_least"))))' "$D/SIZING.json"
  else
    echo "sizing not judged yet (forward 1 of LightX2V still running)"
  fi
}
record() {
  local o e
  e="task #1185 at $(now): $1; LightX2V $(count cpu-lx) of 4 forwards, HyperFlow $(count cpu-hf) of 8 forwards on disk; $(sizing); files $D/cpu-lx/progress.jsonl, $D/cpu-hf/progress.jsonl, $D/SIZING.json; rule $RULE (sha256 644717ee89cc, written before any frame)"
  for o in o413 o440; do
    ( cd "$ROOT" && ttp obligation --task 1185 progress "$o" "$e" ) || echo "oblig1185 $(now): the record for $o failed"
  done
  echo "oblig1185 $(now): recorded: $e"
}
start=$(date +%s); last=$start
record "the CPU pair with the authors' code at 1344x768 (39 frames) is running as chain1185"
while [ ! -e "$RC" ] && [ $(( $(date +%s) - start )) -lt 57600 ]; do
  sleep 60
  if [ $(( $(date +%s) - last )) -ge 6000 ]; then
    record "the CPU pair with the authors' code at 1344x768 (39 frames) is running as chain1185"
    last=$(date +%s)
  fi
done
if [ -e "$RC" ]; then
  record "chain1185 ended with exit $(cat "$RC" 2>/dev/null) (0 pair rendered and read, 3 the sizing stopped it); the task's wake reads it"
fi
exit 0
