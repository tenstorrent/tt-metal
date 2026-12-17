#!/bin/bash
# Task 2076: after the dump job, the reads (CPU only, through fasth3-cpu). Can be run again.
#   post2076.sh [phase, default dump1]
set -u
R=/home/smarton/fasth3/tt-metal
Q=/home/smarton/fasth3/data/t2076
O=$Q/out/${1:-dump1}
P=/home/smarton/fasth3/private/t2076-c2s-speech
PY=$R/python_env/bin/python
cd "$R" || exit 1
mkdir -p "$Q/saved"
"$R/tt-project/harness/bin/fasth3-cpu" "$PY" tt-project/t2076/rows2076.py "$O" /home/smarton/fasth3/data/flash-fl-voice-packet/v6/dump "$Q/saved" > "$Q/saved/rows2076.log" 2>&1
echo "rows rc=$?"
"$R/tt-project/harness/bin/fasth3-cpu" "$PY" tt-project/t2076/wav2076.py "$O" /home/smarton/fasth3/data/t2069/out/coarse1 "$P" > "$Q/saved/wav2076.txt" 2>&1
echo "wav rc=$?"
( cd "$P" && find . -maxdepth 1 -type f ! -name SHA256SUMS -printf '%f\0' | sort -z | xargs -0 sha256sum > SHA256SUMS.new && mv SHA256SUMS.new SHA256SUMS )
( cd "$O" && sha256sum ./*-s42.wav dump/*/meta.json dump/*/c*-f*-va.npy dump/*/c*-f*-xa.npy dump/*/c*-final-audio.npy dump/*/c*-start-audio.npy > "$Q/saved/dump1.sha256" 2>/dev/null )
echo "post2076 done"
