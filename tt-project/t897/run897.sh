#!/bin/bash
# t897 blx04 broker job: run864.sh for the fix head, 6 s clips only (whole clips, then the same latents decoded with
# the base joining and the new one), on the snapshot prep897.sh made. Output: /home/smarton/fasth3/data/t897/out.
# Budget 240 s: job 925 needed about 161 s on a loaded box (pytest 150 s, 6 s before it, about 5 s for python to
# exit and bring the 32 chips back to the idle clock). Job 925's 168 s budget cut that exit 1 s after pytest's
# summary, so the broker had to reset the box. The wrapper's `timeout` is the only time limit that acts (the
# driver's own timeout mark is 10800 s) and it cannot close the device: it now sits 59 s past a normal end.
# Exit 0: passed; 7: out of time after a long run; 8: passed, but python was cut while exiting; else failed.
set -o pipefail
R=/home/smarton/fasth3/data/t897; D=/home/smarton/fasth3/tt-metal/tt-project/t864
W=$R/tree; B=/home/smarton/fasth3/tt-metal/tt-project/worktrees/t764
HEAD_SHA=3a8e260ebf231bce5ba218ca38f6a884b12820a4
T0=$(date +%s); END=$((T0 + 232))
[ "$(cat $W/COMMIT 2>/dev/null)" = $HEAD_SHA ] || { echo "[t864] $W is not a snapshot of $HEAD_SHA"; exit 3; }
DRV=$W/models/tt_dit/tests/models/minimax_h3/test_t864_drive.py
cmp -s $D/test_t864_drive.py $DRV || { echo "[t864] driver in the snapshot is stale: run prep864.sh"; exit 3; }
git -C $B diff --quiet dd353bb06b04 -- ttnn tt_metal || { echo "[t864] built tree $B differs from dd353bb06b04"; exit 3; }
source /home/smarton/fasth3/tt-metal/python_env/bin/activate
export LD_LIBRARY_PATH=$B/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TT_METAL_HOME=$B PYTHONPATH=$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp HF_HUB_OFFLINE=1
export TT_METAL_CACHE=$R/jit
unset H3_SOL_ATTN H3_SOL_TAU MINIMAX_H3_SDPA_MM_FIDELITY MINIMAX_H3_RECAPTURE_KEEPS_AUDIO MINIMAX_H3_DIT_FSDP \
  MINIMAX_H3_TOPOLOGY MINIMAX_H3_ADALN_PRECOMPUTE MINIMAX_H3_ADALN_PRECOMPUTE_ROWS SLURM_JOB_ID \
  H3_VAE_ASSEMBLE_BESIDE_DECODE MINIMAX_H3_LOWRES_STEPS MINIMAX_H3_LOWRES_SCALE TT_DIT_HOST_BUFFER_POOL_MB \
  TT_DIT_HOST_BUFFER_SPARES
for v in $(env | sed -n 's/^\(H3_SOL_[A-Z0-9_]*\)=.*/\1/p'); do unset $v; done
export MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3
export H3_TRANSFORMER_FILE=/home/smarton/models/10eros-max/10Eros_Max_h3_8stepTURBO_beta7_fix1.safetensors
export H3_TRANSFORMER_LAYOUT=comfy_pruned MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1
export TT_DIT_CACHE_DIR=/home/smarton/fasth3/data/t648/dit_cache/eros MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1
for f in $B/ttnn/ttnn/_ttnn.so $B/build_Release/lib/_ttnncpp.so $MINIMAX_H3_MODEL_PATH/transformer $H3_TRANSFORMER_FILE $H3_TRANSFORMER_FILE.sha256ok; do
  [ -r $f ] || { echo "[t864] missing $f"; exit 3; }; done
OUT=$R/out
mkdir -p $OUT/home $R/tmp $TT_METAL_CACHE; cd $OUT || exit 3
[ -e len6.ok ] && { echo "[t864] 6 s already passed"; echo "T864_EXIT=0"; exit 0; }
left=$((END - $(date +%s)))
[ -s results.jsonl ] && mv results.jsonl results.cut.$T0.jsonl  # rows of a run that was cut: this run starts over
echo "[t864] host=$(hostname) head=$HEAD_SHA $(date -u '+%F %T') UTC" | tee -a run.log
( export T864_SECONDS=6 HOME=$OUT/home T864_OUT=$OUT T864_DEADLINE=$((END - 40)) T864_JOB=$T0
  env | grep -E '^(MINIMAX|TT_|HF_|H3_|LTX_|T864|PYTHONPATH)' | sort >> run.log
  timeout --foreground -k 8 $((left - 12)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
    "$DRV" -k test_t864 2>&1 | tee run.last.log; exit ${PIPESTATUS[0]} ); prc=$?
cat run.last.log >> run.log
echo "[t864] rc=$prc len6=$([ -e len6.ok ] && echo 1 || echo 0) len10=$([ -e len10.ok ] && echo 1 || echo 0) lines=$(cat results.jsonl 2>/dev/null | wc -l) job_s=$(($(date +%s) - T0))" | tee -a run.log
RC=${prc/#0/6}
if [ -e len6.ok ] && [ "$prc" = 0 ]; then RC=0
elif [ -e len6.ok ] && grep -qE "^=+ 1 passed" run.last.log; then
  RC=8; echo "[t864] passed, but python was cut while exiting (rc $prc): the rows stand, the device was not closed" | tee -a run.log
elif [ "$prc" = 0 ] && grep -qE "^=+ 1 passed" run.last.log; then RC=7; echo "[t864] out of time, progress kept" | tee -a run.log
# a slow first run on cold kernel caches ends in the wrapper's timeout: the compiled kernels stay, a rerun goes on
elif [ $(($(date +%s) - T0)) -ge 120 ] && { [ "$prc" = 124 ] || [ "$prc" = 137 ]; }; then
  RC=7; echo "[t864] timed out after a long run, caches kept" | tee -a run.log
else echo "[t864] did not pass" | tee -a run.log; fi
echo "T864_EXIT=$RC"; exit $RC
