#!/bin/bash
# Task 2037: task 2003's reader (words with times, share of the line understood, likeness) on the six clips of a form.
#   bash read2037.sh <text|voice>      on yyz2-c31u02, CPU only (8 threads, nice 19)
# Reads $Q/in/<form>-s<seed>-<plain|cue>.npy and $Q/in/voice.wav; writes $Q/read-<form>.jsonl and .log.
R=/mnt/raid/smarton/fasth3-t1735; Q=$R/t2037; F=$1
args=()
for s in 42 43 44; do for k in plain cue; do
  [ -s "$Q/in/$F-s$s-$k.npy" ] || { echo "READ missing $F-s$s-$k"; exit 3; }
  args+=("$F-s$s-$k=$Q/in/$F-s$s-$k.npy")
done; done
rm -f "$Q/read-$F.jsonl"
cd "$Q" || exit 3
T2003_LINE="The quick delivery arrives on Tuesday morning before the market opens." HF_HUB_OFFLINE=1 \
  nice -n 19 "$R/venv/bin/python" -I "$R/t2003/read2003b.py" "$R" "$Q/in/voice.wav" "$Q/read-$F.jsonl" "${args[@]}" \
  > "$Q/read-$F.log" 2>&1
rc=$?
echo "READ $F rc $rc rows $(grep -c . "$Q/read-$F.jsonl" 2>/dev/null)"
[ $rc = 0 ] || tail -5 "$Q/read-$F.log" | cut -c1-300
exit $rc
