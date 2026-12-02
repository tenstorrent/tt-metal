#!/bin/bash
# post1124.sh: the mechanical readings of tw-lxd (lx.d: LightX2V on ltx-rt, everything switched back), run once the
# twins chain has ended, so the wake after it only reads pictures and numbers. CPU only, one process at a time
# through fasth3-cpu. Launch: ttp detach post1124 --step none --idle-ok "waits on the blx04 broker" -- \
#   bash after.sh <the chain's rc file> bash post1124.sh
set -u
T=/home/smarton/fasth3/tt-metal/tt-project; D=/home/smarton/fasth3/data/t1124
CPU=$T/harness/bin/fasth3-cpu; PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
C4=$D/out/lx.d/lx.d-c4-s42.json; EX4=$D/out/lx.d/lx.d-ex4-s44.json
echo "tw-lxd: $(tail -1 $T/t1124/tw-lxd.state 2>/dev/null) done=$(cat $T/t1124/tw-lxd.done 2>/dev/null)"
[ -e $C4 ] || [ -e $EX4 ] || { echo "no lx.d clip: read tw-lxd.log and the job's broker log first"; exit 3; }
cd $D/look2 || exit 2
rc=0
[ ! -e $C4 ] || $CPU $PY -I $T/t1124/look1124.py --out $D/look2 lx.d-c4-s42=$C4 || rc=1
[ ! -e $EX4 ] || $CPU $PY -I $T/t1124/look1124.py --picture $D/ex4-first-448x256.png --out $D/look2 lx.d-ex4-s44=$EX4 || rc=1
cd /home/smarton/fasth3/tt-metal && $CPU $PY -I $T/t1124/sheet1124.py /home/smarton/fasth3/private/hyperflow-8fwd \
  r3-lightx2v-c4 r3b-lightx2v-ex4 || rc=1
echo "post1124 ended rc=$rc $(TZ=America/Los_Angeles date '+%H:%M PST')"
exit $rc
