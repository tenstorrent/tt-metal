#!/bin/bash
# task 1757: make room on lane yyz2-c21u08 for the v1.2 folded weights (63 G; 31 G were free). Runs ON the lane, CPU only.
# Removes only lossless frame files (*.yuv) older than 3 hours under <lane>/out/<label>/ : results of FastH3 tasks that
# are done (1592, 1603, 1612, 1617, 1630, 1637, 1713, 1742, 924); their clips, records and logs stay, and the measured
# results are on blx04 under /home/smarton/fasth3/data/t<N>/. Nothing under t1712/ (task 1739's clips), t1700/ or models/.
set -uo pipefail
T=/mnt/raid/smarton/fasth3-c21u08; L=$T/t1757/removed-frames-$(date +%Y%m%d-%H%M%S).txt
[ "$(hostname -s)" = bh-glx-803-c21u08 ] || { echo "room: only on yyz2-c21u08"; exit 2; }
mkdir -p $T/t1757 || exit 3
echo "before: $(df -h --output=avail /mnt/raid | tail -n 1) free"
find $T/out -xdev -type f -name '*.yuv' -mmin +180 -printf '%s %TY-%Tm-%Td %p\n' > $L
n=$(wc -l < $L); b=$(awk '{s+=$1} END {printf "%.1f", s/1e9}' $L)
echo "frame files to remove: $n, $b GB; by folder:"; awk '{split($3,a,"/"); s[a[7]]+=$1} END {for (k in s) printf "%s %.1f\n", k, s[k]/1e9}' $L | sort | tr '\n' ';' | cut -c1-900; echo
[ "${1:-}" = go ] || { echo "dry run (pass 'go' to remove)"; exit 0; }
cut -d' ' -f3- $L | while IFS= read -r f; do case $f in $T/out/*/*.yuv) nice -n 19 ionice -c3 rm -f -- "$f" ;; *) echo "skipped $f" ;; esac; done
echo "after: $(df -h --output=avail /mnt/raid | tail -n 1) free; list kept in $L"
