#!/bin/bash
# t772 wait probe, model-free and read-only: exit 0 once the three detached jobs of run 3074 have all ended, whatever
# the outcome; 1 while any still runs. vb158c, vb158d: VBench drivers (LightX2V 6 s, hf and d2 against dense), paced by
# harness/bin/fasth3-vbcap (a paused clip is not hung). c6x772: the 10 s d2 chain on blx04, behind other tenants.
P=/home/smarton/fasth3/tt-metal; R=$P/tt-project/state/runs/3074
left=""
# arguments, if any: the detached jobs to wait on, as <run dir>/<name> (default: the three above)
[ $# -gt 0 ] || set -- $R/vb158c $R/vb158d $R/c6x772
for j in "$@"; do
  $P/tt-project/harness/bin/ttp detach --check $j > /dev/null 2>&1
  [ $? -eq 1 ] && left="$left ${j##*/}"
done
n=$(grep -ls '^VB ' /home/smarton/fasth3/data/t772/vb/lightx2v_f158.*.log 2>/dev/null | wc -l)
if [ -z "$left" ]; then echo "t772: the detached jobs have ended ($n clips scored)"; exit 0; fi
echo "t772: waiting on$left ($n clips scored; scoring runs under the blx04 cap of 4, chain c6 behind blx04's tenants)"; exit 1
