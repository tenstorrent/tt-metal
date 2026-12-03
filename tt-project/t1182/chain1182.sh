#!/bin/bash
# chain1182.sh: task #1182, steps 1 and 2 in one detached job. CPU only, no device job.
#   1. ComfyUI's forward 1 on the device's own 270 text rows (run1182cpu.sh -> blocks1182.py), rows after each block kept
#   2. the device's kept rows (task #1176, blx04 job 289) against this run's rows: cmp1182.py (the gate, then every
#      block), then feat1182.py (per feature). A missed gate ends the chain after cmp's report.
# Tables go to /home/smarton/fasth3/data/t1182/out/ (copied into tt-project/t1182/ by the wake that reads them).
set -u
P=/home/smarton/fasth3/tt-metal/tt-project
D=$P/t1182
R=/home/smarton/fasth3/data/t1182
K=/home/smarton/fasth3/data/t1176
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
mkdir -p "$R/out" "$R/cwd"
avail=$(free -g | awk '/^Mem:/{print $7}')
echo "chain1182: start $(date -u +%FT%TZ), available memory $avail G, load $(cut -d' ' -f1-3 /proc/loadavg)"
[ "$avail" -ge 140 ] || { echo "chain1182: under 140 G available: not started"; exit 75; }
"$D/run1182cpu.sh"; rc=$?
echo "chain1182: forward 1 ended rc $rc at $(date -u +%FT%TZ)"
[ $rc -eq 0 ] || { echo "CHAIN1182 ended rc $rc (forward)"; exit $rc; }
(cd "$R/cwd" && "$P/harness/bin/fasth3-cpu" "$PY" -I -B "$D/cmp1182.py" "$R/comfy" "$K/out/v1t.rb" "$R/out/blocks-devtext.txt"); rc=$?
echo "chain1182: cmp ended rc $rc at $(date -u +%FT%TZ)"
[ $rc -eq 0 ] || { echo "CHAIN1182 ended rc $rc (cmp; 5 = the gate was missed)"; exit $rc; }
(cd "$R/cwd" && "$P/harness/bin/fasth3-cpu" "$PY" -I -B "$D/feat1182.py" "$R/comfy" "$K/out/v1t.rb/v1t.rb-c4r-r-f8-x-s42.1.blocks" "$R/out/blocks-devtext-features.txt"); rc=$?
echo "chain1182: feat ended rc $rc at $(date -u +%FT%TZ)"
echo "CHAIN1182 ended rc $rc"
exit $rc
