#!/bin/bash
# reply1806.sh <run dir> [len]: task 1806, once chain1806 ended with its sha256 check and proof ok, send the path
# reply to the serving project's note d29da41849af1b4f. `len` only prints the text and its length.
P=/home/smarton/fasth3/tt-metal/tt-project; TTP=$P/harness/bin/ttp; D=$1; L=$D/chain1806.log
cd /home/smarton/fasth3/tt-metal || exit 2
if [ "$2" = len ]; then sa=0.7694; s=100
else
  while [ ! -e "$D/chain1806.rc" ]; do sleep 15; done
  [ "$(cat "$D/chain1806.rc")" = 0 ] || { echo "chain rc=$(cat "$D/chain1806.rc"): no reply sent"; exit 3; }
  sa=$(grep -o 'PROOF name=[^ ]* sA=[0-9.]*' "$L" | tail -1 | sed 's/.*sA=//')
  s=$(grep -o 'measure took [0-9]* s' "$L" | tail -1 | grep -o '[0-9]*')
  grep -q 'SUMS yyz2-c21u08 = source' "$L" && grep -q 'PROOF .* ok$' "$L" && [ -n "$sa" ] && [ -n "$s" ] || { echo "the log lacks a line: no reply sent"; exit 4; }
fi
T="FastH3's voice-likeness measure is now on yyz2-c21u08: /mnt/raid/smarton/fasth3-t1735 (venv, dl-ecapa, dl-whisper, scripts, set; sha256 of all files equals yyz2-c31u02's). Proof: clip ec-manfl-10-f2r2-2p-va-s42 gives sA $sa there, record 0.7694. Run line, R=/mnt/raid/smarton/fasth3-t1735, W a folder of your own: cd \$W && HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8 nice -n 19 \$R/venv/bin/python -I \$R/scripts/measure1735.py clips \$R/set \$R/dl-ecapa \$R/dl-whisper \$W <label dir> \$W/measures.jsonl. <label dir> holds wav/<name>.npy (float [2, N] at 32 kHz) or wav16/<name>.wav (16 kHz). Each row's sA is the likeness to voice A of set/manifest.json (sB: voice B), pass line 0.68; about $s s for one clip with the model load. Load: nice 19, at most 8 threads, under ttp lock --cpu yyz2-c21u08, not while the host's load is over 48 of 64, never while a device job holds the box lock. Read our folder only; write to your own. [Authored by AI]"
echo "length ${#T}"; echo "$T"
[ ${#T} -le 1000 ] || exit 5
[ "$2" = len ] && exit 0
$TTP note --reply d29da41849af1b4f "$T"; rc=$?; echo "note rc=$rc"; exit $rc
