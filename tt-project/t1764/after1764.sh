#!/bin/bash
# after1764.sh <rc file of the device chain>: waits for the chain to end 0, then runs the reads (rd1764.sh all) on the
# lane's CPUs under the CPU lock and copies the small results back: tables, measures and rows, stills, pairs, encodes.
# Exit 0 reads and copies done; 3 the chain did not end 0; 4 the reads did not reach their end line; 5 a copy failed.
set -u
RC=$1; TTP=/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp
H=yyz2-c21u08; L=/mnt/raid/smarton/fasth3-c21u08/t1764
D=/home/smarton/fasth3/data/adapter-v12-scene2; P=/home/smarton/fasth3/private/adapter-v12/scene2
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"
say() { echo "$(TZ=America/Los_Angeles date +%H:%M:%S) PST $*"; }
for i in $(seq 1 400); do [ -s "$RC" ] && break; sleep 15; done  # up to 100 min
[ "$(cat "$RC" 2>/dev/null)" = 0 ] || { say "the chain did not end 0 (rc file: $(cat "$RC" 2>/dev/null))"; exit 3; }
mkdir -p "$D" "$P"
say "chain ended 0; reads start"
$TTP lock --cpu --timeout 900 $H -- $SSH -n $H "nice -n 19 $L/rd1764.sh all" > "$D/rd-all.txt" 2>&1
say "reads rc $?"
grep -q "^RD-END all" "$D/rd-all.txt" || { tail -5 "$D/rd-all.txt"; exit 4; }
bad=0
cp1() { $TTP lock --cpu --timeout 900 $H -- rsync -a --partial --timeout=120 -e "$SSH" "$@"; local r=$?; say "copy ${*: -1} <- ${*:1:$#-1}: rc $r"; [ $r = 0 ] || bad=1; }
cp1 $H:$L/rdw/measures $H:$L/rdw/rows "$D/"
for lab in t1764v13-served t1764v12-served t1764v12cold-served; do mkdir -p "$D/out/$lab"; cp1 $H:$L/out/$lab/results.jsonl "$D/out/$lab/"; done
cp1 $H:$L/rdw/stills "$P/"
cp1 $H:$L/rdw/pairs "$P/"
cp1 $H:$L/rdw/enc "$D/"
/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp lock --cpu --timeout 900 $H -- /home/smarton/fasth3/tt-metal/tt-project/t1764/reads1764.sh owl > "$D/reads-owl.txt" 2>&1; say "hiss and detail reads on scene 2: rc $?"
[ $bad = 0 ] || exit 5
say "done"
