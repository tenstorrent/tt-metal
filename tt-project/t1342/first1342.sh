#!/bin/bash
# Task 1342: the early measure for the FIRST: note. Waits until both card twins' clips are kept (all-off and as-served)
# or the relay more1342 has ended, then decodes the all-off twin's latents with the reference VAE on CPU and runs
# post1342.sh. The relay goes on by itself and measures again at its end. Start it detached.
# exit: 0 measured (or the relay had measured already); 5 the measure failed.
set -u
D=/home/smarton/fasth3/tt-metal/tt-project/t1342
R=/home/smarton/fasth3/data/t1342
RUN=/home/smarton/fasth3/tt-metal/tt-project/state/runs/4887
while [ ! -e $RUN/more1342.rc ]; do
  [ -e $R/out/full/full-card.json ] && [ -e $R/out/srv/srv-card.json ] && break
  sleep 30
done
[ ! -e $RUN/more1342.rc ] || { echo "first1342: the relay ended first (rc $(cat $RUN/more1342.rc)); its measure stands"; exit 0; }
bash $D/xdec1342.sh full-card || echo "first1342: xdec1342 rc $?"
bash $D/post1342.sh || exit 5
