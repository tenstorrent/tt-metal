#!/bin/bash
# hop1876.sh [TAG]: task 1876, the device row subset (sub1876.py's output, bf16, about 270 MB) from yyz2-d30u08 to
# blx04 and on to yyz2-d26u08, where the authors' subsets are and the compare runs. Resumable (rsync --partial).
# Round 1 carries what the rows of blocks 0-5 need, round 2 the rest. The copy lane runs at about 0.15 MB/s.
set -uo pipefail
TAG=${1:-dev-f1-ptext}
S=yyz2-d30u08:/mnt/raid/smarton/fasth3-t1876/out/$TAG/sub/
L=/home/smarton/fasth3/data/lightx2v-block-read/sub/$TAG/
R=yyz2-d26u08:/home/smarton/fasth3-t1876/sub-$TAG/
CP() { timeout 3300 ttp copy -- rsync -a --partial --timeout=120 -e "ssh -o BatchMode=yes -o ConnectTimeout=20" "$@"; }
FIRST=(--include=rows.json --include=packed.pt --include=token_refiner.pt --include=context_embedder.pt
  --include=audio_proj_in.pt --include='block0[0-5].pt' --include=v.pt --include=va.pt --include='block00.in.*' --exclude='*')
mkdir -p "$L"
CP "${FIRST[@]}" "$S" "$L"; a=$?
CP "${FIRST[@]}" "$L" "$R"; b=$?
echo "[hop1876 $TAG $(TZ=America/Los_Angeles date '+%H:%M:%S PST')] round 1 rc $a $b"
[ "${HOP_ROUNDS:-2}" = 1 ] && { [ $a = 0 ] && [ $b = 0 ]; exit; }
CP "$S" "$L"; a=$?
CP "$L" "$R"; b=$?
echo "[hop1876 $TAG $(TZ=America/Los_Angeles date '+%H:%M:%S PST')] round 2 rc $a $b: $(ls "$L" | wc -l) files"
[ $a = 0 ] && [ $b = 0 ]
