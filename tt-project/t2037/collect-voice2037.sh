#!/bin/bash
# Task 2037: once the voice chain (chain2037.sh voice) has ended, collect the voice clips, read them with task 2003's
# readers and print the rows of both forms. Host work only (no device). A rerun repeats the steps over the same files.
#   bash collect-voice2037.sh <run dir that holds t2037-voice.rc>
# Prints COLLECT lines; exit 0 = rows written to $P/rows-all.md, 3 = the chain did not end, 4 = no clip pair to read.
set -u
ROOT=/home/smarton/fasth3/tt-metal
RUN=$1
T=$ROOT/tt-project/t2037
D=/home/smarton/fasth3/data/t2037
O=$D/out/voice
P=/home/smarton/fasth3/private/audio-flash/t2037-cue
H=yyz2-c31u02
Q=/mnt/raid/smarton/fasth3-t1735/t2037
PY=$ROOT/python_env/bin/python
M=/tmp/t2003x/m.py
[ -s "$M" ] || M=$ROOT/tt-project/worktrees/t2003-notes/tt-project/t2003/metrics2003.py
cd "$ROOT" || exit 3
now() { TZ=America/Los_Angeles date '+%H:%M:%S PST'; }

n=0
while [ ! -s "$RUN/t2037-voice.rc" ]; do
  sleep 20
  n=$((n + 1))
  [ "$n" -gt 270 ] && { echo "COLLECT $(now) the chain has no rc after 90 min"; exit 3; }
done
echo "COLLECT $(now) chain rc $(tr -d '\n' < "$RUN/t2037-voice.rc")"
tail -4 "$D/chain-steps.log" 2>/dev/null | cut -c1-300
done_n=$(ls "$O"/a2/s4[234]/done "$O"/a2_cue/s4[234]/done 2>/dev/null | wc -l)
echo "COLLECT clips done $done_n of 6"
if [ "$done_n" -lt 6 ]; then
  echo "COLLECT chain log tail:"
  tail -20 "$RUN/t2037-voice.log" 2>/dev/null | cut -c1-300
fi

# the pair of a seed must come from the same start noise
python3 -I - "$O" <<'EOF'
import json, sys
O = sys.argv[1]
def rows(arm):
    out = {}
    try:
        for line in open(f"{O}/{arm}/results.jsonl"):
            try:
                j = json.loads(line)
            except ValueError:
                continue
            if j.get("kind") == "clip":
                out[j["seed"]] = j
    except OSError as e:
        print("COLLECT noise: no rows for", arm, e)
    return out
a, b = rows("a2"), rows("a2_cue")
for s in (42, 43, 44):
    if s not in a or s not in b:
        print(f"COLLECT noise s{s}: row missing (plain {s in a}, cue {s in b})")
        continue
    na, nb = a[s]["noise"], b[s]["noise"]
    same = all(na.get(k) == nb.get(k) for k in ("video", "audio", "cond_anchor", "cond_first", "cond_rows"))
    print(f"COLLECT noise s{s}: same {same} hooked {na.get('hooked')}/{nb.get('hooked')} drawn_as {nb.get('drawn_as')} "
          f"video {na.get('video')}/{nb.get('video')} audio {na.get('audio')}/{nb.get('audio')} "
          f"wall_s {a[s].get('wall_s')}/{b[s].get('wall_s')} forwards {a[s].get('forwards')}/{b[s].get('forwards')}")
EOF

tt-project/harness/bin/fasth3-cpu bash "$T/mkclips2037.sh" "$O" a2 voice "$P/voice" 4 2>&1 | grep '^MK' | cut -c1-200
labels=""
for s in 42 43 44; do
  for k in plain cue; do
    [ -s "$P/voice/voice-s$s-$k.npy" ] && labels="$labels voice-s$s-$k=$P/voice/voice-s$s-$k.npy"
  done
done
[ -n "$labels" ] || { echo "COLLECT $(now) no voice clip to read"; exit 4; }

# the transcripts and the likeness (CPU host), then loudness and clipped samples (here)
rsync -q --partial "$P"/voice/*.npy "$H:$Q/in/" || echo "COLLECT copy to $H failed rc $?"
tt-project/harness/bin/ttp lock --cpu "$H" -- ssh -o BatchMode=yes -o ConnectTimeout=12 "$H" "bash $Q/read2037.sh voice" 2>&1 | tail -3 | cut -c1-300
rsync -q "$H:$Q/read-voice.jsonl" "$P/" || echo "COLLECT fetch of read-voice.jsonl failed rc $?"
# shellcheck disable=SC2086
tt-project/harness/bin/fasth3-cpu "$PY" -I "$M" $labels > "$P/metrics-voice.log" 2>&1
echo "COLLECT metrics rc $? rows $(grep -c 'T2003 row' "$P/metrics-voice.log")"
python3 -I "$T/rows2037.py" "$P/read-text.jsonl" "$P/metrics-text.log" "$P/read-voice.jsonl" "$P/metrics-voice.log" > "$P/rows-all.md" 2> "$P/rows-all.err"
echo "COLLECT $(now) rows rc $? lines $(wc -l < "$P/rows-all.md")"
grep '^| voice\|^VERDICT' "$P/rows-all.md" | cut -c1-400
echo "COLLECT done"
