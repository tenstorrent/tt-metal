#!/bin/bash
# t336 depth-to-space fold A/B: one broker job, each arm (LTX_VAE_FOLD_D2S=0, then 1) in its own pytest process.
# Random-weight decoder, 5 random latents (no weight files read). Arms must give identical md5 per seed.
W=${W:-/home/smarton/fasth3/tt-metal/tt-project/worktrees/t336}; BASE=/home/smarton/fasth3/tt-metal
DATA=/home/smarton/fasth3/tt-metal/tt-project/data/g15
OUT=${OUT:-$DATA/t336-out}; PYTEST_S=${PYTEST_S:-280}
ARMS=${ARMS:-"0 1"}
cd $W; source $BASE/python_env/bin/activate
# Disk guard: new JIT cache only with >=150 GB free on /home and the project under 100 GB.
free=$(df --output=avail -BG /home | tail -1 | tr -dc 0-9); [ "${free:-0}" -ge 150 ] || { echo "[t336] /home free ${free}G < 150G"; exit 5; }
gb=$(timeout 120 du -sxBG /home/smarton/fasth3 | cut -f1 | tr -dc 0-9); [ "${gb:-0}" -le 100 ] || { echo "[t336] project ${gb}G > 100G"; exit 5; }
export TT_METAL_HOME=$W PYTHONPATH=$W:$W/ttnn:$W/tools HF_HUB_OFFLINE=1
export TT_METAL_CACHE=$DATA/t336-cache AB_OUT_DIR=$OUT/yuv
mkdir -p $OUT
pg=""
cleanup() { [ -n "$pg" ] && kill -TERM -- -$pg 2>/dev/null; sleep 2; [ -n "$pg" ] && kill -KILL -- -$pg 2>/dev/null; }
trap 'cleanup; exit 143' TERM INT
trap cleanup EXIT
echo "[t336] host=$(hostname) commit=$(git -C $W rev-parse HEAD) $(date -u '+%F %T')" | tee $OUT/run.log
rc=0
for arm in $ARMS; do
  T0=$(date +%s)
  setsid env LTX_VAE_FOLD_D2S=$arm python -u -m pytest -sv --timeout=$PYTEST_S \
    models/tt_dit/tests/models/ltx/test_vae_ltx_fold_d2s_ab.py > $OUT/arm$arm.log 2>&1 &
  pg=$!
  wait $pg; r=$?; pg=""
  echo "[t336] arm=$arm rc=$r wall=$(( $(date +%s) - T0 )) s" | tee -a $OUT/run.log
  grep -E '^AB |PASSED|FAILED|Error' $OUT/arm$arm.log | tee -a $OUT/run.log
  [ $r -ne 0 ] && { rc=$r; break; }
done
if [ $rc -eq 0 ] && [ "$ARMS" = "0 1" ]; then
  for s in 0 1 2 3 4; do
    a=$(grep "arm=d0 seed=$s " $OUT/run.log | sed 's/.*md5=//'); b=$(grep "arm=d1 seed=$s " $OUT/run.log | sed 's/.*md5=//')
    if [ -n "$a" ] && [ "$a" = "$b" ]; then echo "[t336] seed=$s md5 MATCH $a"; else echo "[t336] seed=$s md5 DIFF $a $b"; rc=9; fi
  done | tee -a $OUT/run.log
  grep -q "md5 DIFF" $OUT/run.log && rc=9
fi
echo "T336_EXIT=$rc" | tee -a $OUT/run.log
exit $rc
