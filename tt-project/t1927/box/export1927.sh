#!/bin/bash
# Task 1927 export on yyz2-d30u08 (CPU only, nice 19, FastH3's own folder): export1927.py over the six raw clips of
# the job, one clip at a time. Before each clip it waits for a gap between broker jobs (at most 10 minutes a clip;
# the broker's status is read, nothing is sent to it); a FastH3 timing job that starts meanwhile stops this by
# itself (the kit's quiet.sh pauses FastH3's CPU work that lies in these folders).
#   nohup bash export1927.sh > export.log 2>&1 &
set -u
T=/mnt/raid/smarton/fasth3-d30u08
Q=$T/t1927; O=$Q/out/main; E=$Q/out/export
cd $Q || exit 2
mkdir -p $E
busy() { tt-device-mcp status 2> /dev/null | awk '/^RUNNING/ { r = 1; next } /^QUEUED/ { r = 0 } r && /^ +[0-9]+ / { n++ } END { exit !n }'; }
for arm_seed in a-s42 b-s42 a-s43 b-s43 a-s44 b-s44; do
  f=$O/frames-$arm_seed.npy
  [ -s $f ] || { echo "export1927: missing $f"; continue; }
  w=0
  while busy && [ $w -lt 600 ]; do sleep 60; w=$((w + 60)); done
  echo "export1927 $arm_seed starts after a wait of $w s, load $(cut -d' ' -f1 /proc/loadavg) at $(TZ=America/Los_Angeles date +%H:%M:%S) PST"
  nice -n 19 $T/venv/bin/python -I $Q/bin/export1927.py $E $f || echo "export1927: $arm_seed failed rc $?"
done
ls $E/*.mp4 2> /dev/null | wc -l | sed 's/^/export1927 files /'
(cd $E && sha256sum *.mp4 > SHA256SUMS 2> /dev/null)
echo "export1927 ends at $(TZ=America/Los_Angeles date +%H:%M:%S) PST"
