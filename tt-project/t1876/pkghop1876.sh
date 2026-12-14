#!/bin/bash
# pkghop1876.sh: task 1876, the authors' block 0 inputs (pkg1876.py's package, about 36 MB) from yyz2-d26u08 to blx04
# and on to yyz2-d30u08's in/b0-authors/, then mkproj1876.py there rebuilds proj_in.pt (2 threads, nice 19).
# Resumable (rsync --partial). Ends with one line: "[pkghop1876 ...] rc <pull> <push> <script> <mkproj>".
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
S=yyz2-d26u08:/home/smarton/fasth3-t1876/pkg-b0/
L=/home/smarton/fasth3/data/lightx2v-block-read/pkg-b0/
D=/mnt/raid/smarton/fasth3-t1876
CP() { timeout 3300 ttp copy -- rsync -a --partial --timeout=120 -e "ssh -o BatchMode=yes -o ConnectTimeout=20" "$@"; }
mkdir -p "$L"
CP "$S" "$L"; a=$?
CP "$L" "yyz2-d30u08:$D/in/b0-authors/"; b=$?
CP "$HERE/mkproj1876.py" "yyz2-d30u08:$D/bin1876/"; c=$?
timeout 900 ssh -o BatchMode=yes -o ConnectTimeout=20 yyz2-d30u08 "cd $D && nice -n 19 env -i PATH=/usr/bin:/bin HOME=$D/tmp OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 /mnt/raid/smarton/fasth3-d30u08/venv/bin/python -I -B bin1876/mkproj1876.py in/b0-authors in/b0-authors/proj_in.pt 2>&1 | tail -n 6; exit \${PIPESTATUS[0]}"; d=$?
echo "[pkghop1876 $(TZ=America/Los_Angeles date '+%H:%M:%S PST')] rc $a $b $c $d"
[ $a = 0 ] && [ $b = 0 ] && [ $c = 0 ] && [ $d = 0 ]
