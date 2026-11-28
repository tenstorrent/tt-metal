#!/bin/bash
# t946 blx04 broker job (from t900's run900.sh): 10Eros-Max v1.0 as sulphur serves it, 10 s (243 frames), 1344x768,
# 8 forwards, one model load; the text job, seeds 2, 3 and 4, arms as blocks (test_t946_drive.py): dense, sol10np
# (H3_SOL_TAU=1.97 H3_SOL_POOLED=0: the setting to land), then sol22 (the preset, last: speed only), on the snapshot
# prep946.sh made of the task branch (ltx-rt 5cb1f0c2f2e with the H3_SOL_POOLED switch).
# Output: /home/smarton/fasth3/data/t946/out/f243_t2v/ (<arm>_s<seed>.mp4, .audio.npy, results.jsonl, done);
# job logs in out/batch/. Ends itself before 600 s. Disk is checked by device-lint before the submit (#804).
# A rerun resumes after the clips kept.
# Exit 0: the cell is done; 7: out of time or a slow cold start, progress kept; else failed.
set -o pipefail
G=/home/smarton/fasth3/tt-metal; D=$G/tt-project/t946; R=/home/smarton/fasth3/data/t946
W=$R/tree; B=$G/tt-project/worktrees/t946
T0=$(date +%s); END=$((T0 + 570))
PLAN='f243_t2v=dense,sol10np,sol22'
C=$R/out/f243_t2v
gens() { [ -f $C/results.jsonl ] && wc -l < $C/results.jsonl || echo 0; }
CODE=$(cat $W/COMMIT 2>/dev/null); [ -n "$CODE" ] || { echo "[t946] no snapshot $W: run prep946.sh"; exit 3; }
DRV=$W/models/tt_dit/tests/models/minimax_h3/test_t946_drive.py
cmp -s $D/test_t946_drive.py $DRV || { echo "[t946] driver in the snapshot is stale: run prep946.sh"; exit 3; }
source $G/python_env/bin/activate
export LD_LIBRARY_PATH=$B/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TT_METAL_HOME=$B TT_METAL_RUNTIME_ROOT=$B TT_METAL_CACHE=$R/jit
export PYTHONPATH=$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp HF_HUB_OFFLINE=1
unset CI TT_METAL_DEVICE_PROFILER TT_METAL_PROFILER_DIR TT_METAL_WATCHER H3_TRANSFORMER_FILE H3_TRANSFORMER_LAYOUT \
  MINIMAX_H3_SDPA_MM_FIDELITY MINIMAX_H3_RECAPTURE_KEEPS_AUDIO MINIMAX_H3_DIT_FSDP MINIMAX_H3_TOPOLOGY \
  MINIMAX_H3_ADALN_PRECOMPUTE MINIMAX_H3_ADALN_PRECOMPUTE_ROWS SLURM_JOB_ID H3_VAE_ASSEMBLE_BESIDE_DECODE \
  MINIMAX_H3_LOWRES_STEPS MINIMAX_H3_LOWRES_SCALE TT_DIT_HOST_BUFFER_POOL_MB TT_DIT_HOST_BUFFER_SPARES \
  MINIMAX_H3_LORA_PATH MINIMAX_H3_LORA_STRENGTH MINIMAX_H3_VIDEO_SHIFT MINIMAX_H3_AUDIO_SHIFT \
  MINIMAX_H3_AGMM_MODE MINIMAX_H3_FF_UP_MM_FIDELITY MINIMAX_H3_QKV_MM_FIDELITY
for v in $(env | sed -n 's/^\(H3_SOL_[A-Z0-9_]*\)=.*/\1/p'); do unset $v; done
export MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1
export TT_DIT_CACHE_DIR=$R/dit_cache MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1
# 10Eros-Max v1.0 Turbo, the file sulphur serves, read in place
export H3_TRANSFORMER_FILE=/home/sulphur/models/v1/v1t.safetensors H3_TRANSFORMER_LAYOUT=comfy_pruned
E=$R/dit_cache/minimax-h3; KEYS=/home/smarton/fasth3/data/t828/keys
LEAF=$E/comfy_pruned_$(basename $H3_TRANSFORMER_FILE .safetensors)_$(stat -Lc %s $H3_TRANSFORMER_FILE)_resident_adaln
NEED="$B/ttnn/ttnn/_ttnn.so $B/build_Release/lib/_ttnncpp.so $MINIMAX_H3_MODEL_PATH/transformer $E/text_encoder"
NEED="$NEED $E/vae_decoder_t7_h16_w16_pxdenorm $E/audio_decoder_split-full_pack5x2-6x4_pp_act-fused_wp3"
NEED="$NEED $H3_TRANSFORMER_FILE $LEAF/TP4_0_SP8_1_mesh4x8_bf16/cache_dict.json"
for f in $NEED; do [ -r $f ] || { echo "[t946] missing $f"; exit 3; }; done
[ ! -e $C/done ] || { echo "[t946] the cell is done already"; echo "T946_EXIT=0"; exit 0; }
OUT=$R/out/batch; mkdir -p $OUT/home $R/tmp; cd $OUT || exit 3
export HOME=$OUT/home T946_PLAN=$PLAN T946_ROOT=$R/out T946_FRAMES=243 T946_KEYS=$KEYS T946_KERNELS=head:$(cut -c1-11 $W/COMMIT)
export T946_DEADLINE=$((END - 40)) T946_JOB=${TT_DEVICE_MCP_JOB_TAG%%-*} T946_SEEDS=2,3,4
g0=$(gens); left=$((END - $(date +%s)))
echo "[t946] plan=$PLAN job=$T946_JOB host=$(hostname) code=$CODE build=$B $(date -u '+%F %T') UTC" | tee -a run.log
env | grep -E '^(MINIMAX|TT_|HF_|H3_|LTX_|T946|PYTHONPATH)' | sort >> run.log
timeout --foreground -k 10 $((left - 5)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
  --timeout=$((left - 15)) "$DRV" -k test_t946 2>&1 | tee run.last.log; prc=${PIPESTATUS[0]}
cat run.last.log >> run.log
ok=0; [ "$prc" = 0 ] && grep -qE "^=+ 1 passed" run.last.log && ! grep -qE "^=+ .*(failed|error|skipped)" run.last.log && ok=1
g1=$(gens); todo=1; [ -e $C/done ] && todo=0
echo "[t946] rc=$prc passed=$ok gens $g0 -> $g1 cells left: $todo job_s=$(($(date +%s) - T0))" | tee -a run.log
RC=${prc/#0/6}
if [ $ok = 1 ] && [ "$todo" = 0 ]; then RC=0
elif [ $ok = 1 ]; then RC=7; echo "[t946] out of time, progress kept" | tee -a run.log
# a slow first run on cold kernel caches ends in pytest's timeout: the compiled kernels stay, a rerun goes on
elif [ $(($(date +%s) - T0)) -ge 150 ] && { [ "$prc" = 124 ] || [ "$prc" = 137 ] || grep -qE 'Timeout >[0-9.]+s|\+\+ Timeout \+\+' run.last.log; }; then
  RC=7; echo "[t946] timed out after a long run, caches kept" | tee -a run.log
else
  echo "T946_PYTEST_FAIL rc=$prc: $(grep -m1 -E 'Error|FAILED|Timeout|Traceback' run.last.log | cut -c1-200)" | tee -a run.log
fi
echo "T946_EXIT=$RC"; exit $RC
