#!/bin/bash
# t808: the steps after chain a, in order, so no model run is spent on starting each one:
#   wait for chain a (a.done = 0) -> CPU test by exact id on a saved low-res latent -> upscale808.sh (the 10 host
#   upscales) -> chain b on the blx04 broker (arms 2u,5u) -> the 10 s latent size timed alone (no t808 device job
#   or VBench beside it) -> post808.sh (sheets, PSNR/PCC/audio cosine, VBench of all four arms) -> rows.
# Launch: ttp detach pipe808 --cores 16 --idle-ok "host upscales and VBench, with waits on the blx04 broker between"
#         -- bash /home/smarton/fasth3/tt-metal/tt-project/t808/pipe808.sh
# Writes pipe808.done (exit code) and pipe808.steps (one line per step) in the task folder. A rerun skips the
# upscales, device cells and post results that exist.
set -o pipefail
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t808; PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
M=$D/pipe808.done; S=$D/pipe808.steps; rm -f $M
FRAMES=${FRAMES:-158}; FW=${FW:-8}
step() { echo "$(TZ=America/Los_Angeles date '+%m-%d %H:%M PST') $*" | tee -a $S; }
end() { step "pipe808 exit $1: $2"; echo $1 > $M; ttp progress report $([ $1 = 0 ] && echo result || echo failure) --key t808-pipe "pipe808 exit $1: $2" || true; exit $1; }
while [ ! -s $D/a.done ]; do sleep 30; done
[ "$(cat $D/a.done)" = 0 ] || end 1 "chain a ended $(cat $D/a.done)"
step "chain a done: $(wc -l < $R/out/f${FRAMES}_fw$FW/results.jsonl) gens, $(ls $R/lat/lowres_*.npy | wc -l) low-res latents"
mkdir -p $R/tmp/pytest
(cd $R/tmp/pytest && PYTHONPATH=$D T808_LATENT=$R/lat/lowres_f${FW}_k5_s0_n$FRAMES.npy OMP_NUM_THREADS=8 timeout -k 10 900 $PY -m pytest -p no:cacheprovider -q \
  "$D/test_h3_latent_upscaler.py::test_real_weights_double_height_and_width" > $D/cputest.log 2>&1); rc=$?
step "CPU test on a saved latent rc=$rc: $(tail -1 $D/cputest.log)"
[ $rc = 0 ] || end 2 "CPU test failed"
bash $D/upscale808.sh > $D/upscale808.log 2>&1; rc=$?
step "upscales rc=$rc: $(tail -2 $D/upscale808.log | head -1)"
[ $rc = 0 ] || end 3 "upscales failed"
bash $D/chain808.sh b $FRAMES $FW 2u,5u 5 5 > $D/chainb.out 2>&1
step "chain b ended $(cat $D/b.done 2>/dev/null): $(tail -1 $D/b.results 2>/dev/null)"
bash $D/upscale808.sh time 72 >> $D/upscale808.log 2>&1; step "72-frame timing rc=$?: $(tail -1 $D/upscale808.log | cut -c1-200)"
ARMS="2t 5t"; [ "$(cat $D/b.done 2>/dev/null)" = 0 ] && ARMS="2t 5t 2u 5u"
FRAMES=$FRAMES FW=$FW ARMS="$ARMS" bash $D/post808.sh > $D/post808.log 2>&1; rc=$?
step "post ($ARMS) rc=$rc"
$PY $D/post808.py rows $FRAMES $FW > $D/rows-f${FRAMES}_fw$FW.txt 2>&1 || rc=$((rc ? rc : 5))
[ "$(cat $D/b.done 2>/dev/null)" = 0 ] || end 4 "chain b not done; post ran on the trilinear arms only (rc=$rc)"
end $rc "all steps ran"
