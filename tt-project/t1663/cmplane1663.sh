#!/bin/bash
# cmplane1663.sh <lane folder>: the compare of the stage check, on the lane host (task 1663).
# chain1663c.sh runs it over ssh under the lane's `ttp lock`. CPU only: 4 threads (cmp1663.py's own cap), nice 19,
# one process at a time; it opens no device. Reads out/t1663/<arm>/ and in/t1663/ref/ (the reference's compare
# files), writes out/t1663/cmp/ (CMP-<arm>.txt, CMP-1663b.txt, cmp1663-<arm>.json).
set -uo pipefail
T=${1:?lane folder}; O=$T/out/t1663; R=$T/in/t1663/ref; S=$T/in/t1663/cmp; PY=$T/venv/bin/python
for f in record.json forward00.pt forward01.pt forward02.pt forward03.pt final-latent-video.pt text-state.pt; do
  [ -s $R/$f ] || { echo "CMPLANE FAILED: no $R/$f"; exit 3; }
done
[ -s $S/cmp1663-lxr-fl.json ] || { echo "CMPLANE FAILED: no $S/cmp1663-lxr-fl.json"; exit 3; }
mkdir -p $O/cmp; cp -p $S/cmp1663-lxr-fl.json $O/cmp1663-lxr-fl.json
crc=0
for a in lxr-fl-b lxr-fl-refenc lxr-fl-ref4; do
  [ -e $O/$a/arm.json ] || { crc=4; echo "cmplane: $a has no arm.json"; continue; }
  OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 timeout 600 nice -n 19 $PY -I $S/cmp1663.py $O/$a $R > $O/cmp/CMP-$a.txt 2>&1; r=$?
  if [ $r = 0 ]; then mv -f $O/cmp1663.json $O/cmp1663-$a.json
  else crc=$r; echo "cmplane: cmp1663.py $a rc=$r: $(tail -n 1 $O/cmp/CMP-$a.txt | cut -c1-200)"; fi
done
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 timeout 600 nice -n 19 $PY -I $S/cmp1663b.py $O $R > $O/cmp/CMP-1663b.txt 2>&1; brc=$?
cp -p $O/cmp1663-lxr-fl*.json $O/cmp/ 2>/dev/null
echo "CMPLANE rc=$crc/$brc load $(cut -d' ' -f1 /proc/loadavg): $(grep '^STAGE: ' $O/cmp/CMP-1663b.txt | tail -n 1 | cut -c1-400)"
[ $crc = 0 ] && [ $brc = 0 ] && grep -q '^STAGE: ' $O/cmp/CMP-1663b.txt
