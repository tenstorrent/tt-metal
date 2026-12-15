#!/bin/bash
# Task 1927 export on yyz2-d30u08 (CPU only, nice 19, FastH3's own folder): export1927.py over the six raw clips of
# the job, in one process (about 80 s). It first waits for a gap between broker jobs (the broker's status is read
# every 15 s for at most 7 minutes, nothing is sent to it), then runs; a FastH3 timing job that starts meanwhile
# stops this by itself (the kit's quiet.sh pauses FastH3's CPU work that lies in these folders).
#   nohup bash export1927.sh > export.log 2>&1 &
set -u
T=/mnt/raid/smarton/fasth3-d30u08
Q=$T/t1927; O=$Q/out/main; E=$Q/out/export
cd $Q || exit 2
mkdir -p $E
busy() { tt-device-mcp status 2> /dev/null | awk '/^RUNNING/ { r = 1; next } /^QUEUED/ { r = 0 } r && /^ +[0-9]+ / { n++ } END { exit !n }'; }
w=0
while busy && [ $w -lt 420 ]; do sleep 15; w=$((w + 15)); done
busy && b="a broker job runs" || b="no broker job runs"
echo "export1927 starts after a wait of $w s ($b), load $(cut -d' ' -f1 /proc/loadavg) at $(TZ=America/Los_Angeles date +%H:%M:%S) PST"
nice -n 19 $T/venv/bin/python -I $Q/bin/export1927.py $E $O/frames-a-s42.npy $O/frames-b-s42.npy $O/frames-a-s43.npy $O/frames-b-s43.npy $O/frames-a-s44.npy $O/frames-b-s44.npy || echo "export1927: failed rc $?"
ls $E/*.mp4 2> /dev/null | wc -l | sed 's/^/export1927 files /'
(cd $E && sha256sum *.mp4 > SHA256SUMS 2> /dev/null)
echo "export1927 ends at $(TZ=America/Los_Angeles date +%H:%M:%S) PST, load $(cut -d' ' -f1 /proc/loadavg)"
