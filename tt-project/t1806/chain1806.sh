#!/bin/bash
# chain1806.sh <run dir>: task 1806, after the pull from yyz2-c31u02: check the relay copy's sha256 against the source
# list, push to yyz2-c21u08, check the sha256 there, remove the relay, run the measure on the proof clip.
# Its lines go to stdout (the detached job's log); the verdict lines start with SUMS, PUSH or PROOF.
P=/home/smarton/fasth3/tt-metal/tt-project; TTP=$P/harness/bin/ttp; C=$P/t1806/copy1806.sh
D=$1; S=/home/smarton/fasth3/data/t1806-relay; R=/mnt/raid/smarton/fasth3-t1735; W=$R/proof-t1806
SSH="ssh -o BatchMode=yes -o ConnectTimeout=20"
CLIP=/home/smarton/fasth3/data/split-voice/snd/t1783-sv5/wav/ec-manfl-10-f2r2-2p-va-s42.npy
RECORD=0.7694
END31=1797221700 # 20:15 PST of 12-13: nothing of ours on yyz2-c31u02 after it
say() { echo "$(TZ=America/Los_Angeles date '+%H:%M:%S %Z') $*"; }
cd /home/smarton/fasth3/tt-metal || exit 2
[ -s "$D/sums-c31.txt" ] || { say "no source sha256 list"; exit 2; }

# 1. the pull (a detached job of the same run), with up to 3 more tries while yyz2-c31u02 is open to us
while [ ! -e "$D/pull1806b.rc" ]; do sleep 15; done
rc=$(cat "$D/pull1806b.rc"); n=0
while [ "$rc" != 0 ] && [ $n -lt 3 ] && [ "$(date +%s)" -lt $END31 ]; do
  n=$((n + 1)); say "pull rc=$rc, try $n"; sleep 20
  $TTP lock --shared --timeout 300 yyz2-c31u02 -- bash $C pull; rc=$?
done
[ "$rc" = 0 ] || { say "PULL failed rc=$rc"; exit 3; }
say "pull done"

# 2. the relay copy against the source list
$P/harness/bin/fasth3-cpu bash $C sums relay > "$D/sums-relay.txt" 2> "$D/sums-relay.err"
if cmp -s "$D/sums-c31.txt" "$D/sums-relay.txt"; then say "SUMS relay = source ($(wc -l < "$D/sums-relay.txt") files)"
else say "SUMS relay differs from source"; diff "$D/sums-c31.txt" "$D/sums-relay.txt" | head -20; exit 4; fi

# 3. the push, then the copy on yyz2-c21u08 against the source list
rc=1; n=0
while [ "$rc" != 0 ] && [ $n -lt 4 ]; do
  n=$((n + 1)); $TTP lock --cpu --timeout 900 yyz2-c21u08 -- bash $C push; rc=$?
  [ "$rc" = 0 ] || { say "push rc=$rc, try $n"; sleep 60; }
done
[ "$rc" = 0 ] || { say "PUSH failed rc=$rc"; exit 5; }
say "PUSH done"
$TTP lock --cpu --timeout 900 yyz2-c21u08 -- bash $C sums c21 > "$D/sums-c21.txt" 2> "$D/sums-c21.err"
if cmp -s "$D/sums-c31.txt" "$D/sums-c21.txt"; then say "SUMS yyz2-c21u08 = source ($(wc -l < "$D/sums-c21.txt") files)"
else say "SUMS yyz2-c21u08 differs from source"; diff "$D/sums-c31.txt" "$D/sums-c21.txt" | head -20; exit 6; fi
$SSH yyz2-c21u08 "du -sm $R/venv $R/dl-ecapa $R/dl-whisper $R/scripts $R/set $R"
[ "$S" = /home/smarton/fasth3/data/t1806-relay ] && rm -rf "$S" && say "relay removed"

# 4. the proof clip: not while the host's load is over 48 of 64 (up to 20 min of waiting)
$SSH yyz2-c21u08 "mkdir -p $W/work $W/clips/proof/wav" || exit 7
$TTP copy -- rsync -a -e "$SSH" $CLIP yyz2-c21u08:$W/clips/proof/wav/ || exit 7
n=0
while [ $n -lt 40 ]; do
  l=$($SSH yyz2-c21u08 "cut -d' ' -f1 /proc/loadavg"); [ -n "$l" ] && [ "${l%.*}" -lt 48 ] && break
  n=$((n + 1)); sleep 30
done
say "load on yyz2-c21u08 $l"
t0=$(date +%s)
$TTP lock --cpu --timeout 900 yyz2-c21u08 -- timeout 900 $SSH yyz2-c21u08 "cd $W/work && export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8 && nice -n 19 $R/venv/bin/python -I $R/scripts/measure1735.py clips $R/set $R/dl-ecapa $R/dl-whisper $W/work $W/clips/proof $W/measures-proof.jsonl > $W/measure-proof.log 2>&1; echo measure rc=\$?; tail -5 $W/measure-proof.log | cut -c1-400"
say "measure took $(($(date +%s) - t0)) s"
$SSH yyz2-c21u08 "cat $W/measures-proof.jsonl" > "$D/measures-proof.jsonl" || exit 8
/usr/bin/python3 -I - "$D/measures-proof.jsonl" $RECORD <<'EOF'
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
rec = float(sys.argv[2])
r = rows[-1] if rows else {}
sa = r.get("sA")
ok = sa is not None and abs(sa - rec) <= 0.005
print("PROOF name=%s sA=%s record=%s diff=%s sB=%s sA_whole=%s wer_line=%s %s" % (
    r.get("name"), sa, rec, None if sa is None else round(sa - rec, 4), r.get("sB"), r.get("sA_whole"), r.get("wer_line"),
    "ok" if ok else "BAD"))
sys.exit(0 if ok else 9)
EOF
