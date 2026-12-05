#!/bin/bash
# Task 1342: the device twins beyond the first two chains, then the measure. Waits for chain1342-full and
# chain1342-srv of run 4887 to end, starts each label's chain again (6 jobs a label, 12 for the task: chain1342.sh)
# while its plan is not whole, then decodes the all-off twin's latents with the reference VAE on CPU and runs
# post1342.sh (exports, rows, table, crops sheet). Start it detached; it mostly waits on the blx04 broker.
# exit: 0 both plans whole and measured; 4 a plan not whole (the measure of what exists still ran); 5 the measure failed.
set -u
D=/home/smarton/fasth3/tt-metal/tt-project/t1342
R=/home/smarton/fasth3/data/t1342
RUN=/home/smarton/fasth3/tt-metal/tt-project/state/runs/4887
while [ ! -e $RUN/chain1342-full.rc ] || [ ! -e $RUN/chain1342-srv.rc ]; do sleep 30; done
go() { [ -e "$R/out/$2/done" ] || bash $D/chain1342.sh "$@" || true; }
go full full card cardfl 6 &
a=$!
go srv srv card,stream4 cardfl 6 &
b=$!
wait $a $b
rc=0
[ -e $R/out/full/done ] && [ -e $R/out/srv/done ] || rc=4
bash $D/xdec1342.sh full-card || echo "more1342: xdec1342 rc $?"
bash $D/post1342.sh || rc=5
exit $rc
