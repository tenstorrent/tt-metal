#!/bin/bash
# t789: run B (10 s, 243 frames, Sol; seeds 0-2): waits for its fetch job, then writes the final rows,
# detail sheets (4 forwards: k0, k1, k2, k3, k2@2/3; 8 forwards: k0, k2, k6, k7, k2@2/3, k6@2/3;
# full-resolution centre crops of frames 80 and 200) and #707's audio check of each arm against k0.
# CPU only. Run as: fasth3-cpu bash tt-project/t789/sheetb-789.sh <fetch job's .rc file>
P=/home/smarton/fasth3/tt-metal; R=/home/smarton/fasth3/data/t789; O=$R/cmp
B=/home/smarton/fasth3/data/exabox/t789-b243-1127T112515/out/f243_sol
while [ ! -e "$1" ]; do sleep 20; done
echo "fetch rc=$(cat "$1"); clips: $(ls $B/*.mp4 | wc -l)"
mkdir -p $O/sheets $O/tmp $O/b
for f in 4 8; do
  arms="0 1 2 3 2s23"; [ $f = 8 ] && arms="0 2 6 7 2s23 6s23"
  for s in 0 1 2; do
    in=()
    for k in $arms; do
      c=$B/t2v_fox_f${f}_k${k}_s$s.mp4; [ -s $c ] || { echo "no clip f$f k$k s$s"; continue; }
      ffmpeg -v error -y -threads 4 -i $c -vf "select='eq(n\,80)+eq(n\,200)',crop=672:384,tile=2x1" -frames:v 1 $O/tmp/detb${f}_k${k}_s$s.png < /dev/null && in+=(-i $O/tmp/detb${f}_k${k}_s$s.png)
    done
    ffmpeg -v error -y "${in[@]}" -filter_complex vstack=inputs=$(( ${#in[@]} / 2 )) -frames:v 1 $O/sheets/detailb${f}_s$s.png < /dev/null || echo "sheet f$f s$s failed"
  done
  for k in $arms; do
    [ $k = 0 ] && continue
    d=$O/b/f${f}_k$k; mkdir -p $d/out_hifi2 $d/out_lofi
    for s in 0 1 2; do
      ln -sfn $B/t2v_fox_f${f}_k0_s$s.audio.npy $d/out_hifi2/t2v_fox_s$s.audio.npy
      ln -sfn $B/t2v_fox_f${f}_k${k}_s$s.audio.npy $d/out_lofi/t2v_fox_s$s.audio.npy
    done
    $P/python_env/bin/python -u - $d > $d/audio.log 2>&1 <<'EOF' || echo "audio f$f k$k rc=$?"
import sys
from pathlib import Path

sys.path.insert(0, "/home/smarton/fasth3/tt-metal/tt-project/t707")
import audio707 as m

d = Path(sys.argv[1])
m.ROOTS, m.OUT, m.MODES, m.CASES, m.SEEDS = (d,), d, ("t2v",), ("fox",), (0, 1, 2)
sys.exit(m.main())
EOF
  done
done
echo "sheets: $(ls $O/sheets/detailb*.png 2>/dev/null | wc -l) files; audio: $(ls $O/b/*/audio.txt 2>/dev/null | wc -l) arms"
echo done
