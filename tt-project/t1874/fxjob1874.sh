#!/bin/bash
# Task 1874: the fixture job of control (a) on yyz2-d30u08, run by the broker (never directly).
# Opens one chip, loads no weights, at most 200 s. fxjob1874.sh [arms], arms as "mode:expb,..."
set -uo pipefail
T=/mnt/raid/smarton/fasth3-d30u08; R=/mnt/raid/smarton/fasth3-t1874
O=$R/fx; W=${FX1874_TREE:-$R/w}; B=${FX1874_BUILD:-$R/b/a29b7b89691c}
ARMS=${1:-0:0,2:0,1:0,1:1}
mkdir -p $O/cwd $O/home $O/tmp $O/cache
exec > >(trap '' TERM INT HUP; exec tee -a $O/job.log) 2>&1
[ "$(hostname -s)" = bh-glx-803-d30u08 ] || { echo "fxjob1874: not yyz2-d30u08"; exit 2; }
[ ! -e $T/HOLD ] && [ ! -e $T/NOT-USABLE ] || { echo "HOLD or NOT-USABLE"; exit 75; }
K=$W/tests/tt_metal/tt_metal/test_kernels/compute/fx1874_carried_stats.cpp
for f in $R/fx_carried_stats.py $K $W/tests/tt_metal/tt_metal/test_kernels/dataflow/reader_situ_glu.cpp \
  $B/build_Release/lib $T/venv/bin/python; do
  [ -e $f ] || { echo "missing $f"; exit 3; }
done
if [ -n "${TT_VISIBLE_DEVICES+x}" ]; then
  [ -n "$TT_VISIBLE_DEVICES" ] || { echo "fxjob1874: devices hidden inside the job; nothing opened"; exit 75; }
  MASK="TT_VISIBLE_DEVICES=$TT_VISIBLE_DEVICES"
else
  MASK=
fi
N=$(ls /dev/tenstorrent 2> /dev/null | grep -c '^[0-9]'); [ "$N" = 32 ] || { echo "CHIPS: $N of 32; nothing opened"; exit 4; }
holders() { local d p; for d in /proc/[0-9]*; do p=${d#/proc/}; [ "$p" != $$ ] || continue; ls -l $d/fd 2> /dev/null | grep -q /dev/tenstorrent && echo "open $p $(tr '\0\n' '  ' < $d/cmdline | cut -c1-100)"; done; return 0; }
H=$(holders | grep -v -E "tt-device|broker" | grep open)
[ -z "$H" ] || { echo "chips held by a process that is not the broker; nothing opened: $H" | head -n 4; exit 75; }
NAME=fx-rows-$(TZ=America/Los_Angeles date +%m%d-%H%M%S).json
echo "fxjob1874 arms $ARMS tree $W build $B at $(TZ=America/Los_Angeles date +%H:%M:%S) PST load $(cut -d' ' -f1 /proc/loadavg) kernel $(sha256sum $K | cut -c1-12)"
(cd $O/cwd && exec env -i PATH=$T/venv/bin:/usr/local/bin:/usr/bin:/bin HOME=$O/home TMPDIR=$O/tmp LANG=C.UTF-8 \
  LD_LIBRARY_PATH=$B/build_Release/lib TT_METAL_HOME=$B TT_METAL_KERNEL_PATH=$W PYTHONPATH=$W:$B/ttnn:$B/tools \
  PYTHONDONTWRITEBYTECODE=1 TT_METAL_CACHE=$O/cache $MASK TT_METAL_OPERATION_TIMEOUT_SECONDS=30 \
  FX1874_OUT=$O FX1874_NAME=$NAME FX1874_ARMS=$ARMS \
  timeout -s TERM -k 20 200 $T/venv/bin/python -u $R/fx_carried_stats.py) &
P=$!; trap 'kill -TERM $P 2> /dev/null' TERM INT HUP
while :; do wait $P; rc=$?; kill -0 $P 2> /dev/null || break; done
cp -f $O/$NAME $O/fx-rows.json 2> /dev/null
echo "fxjob1874 exit $rc rows $O/$NAME"
exit $rc
