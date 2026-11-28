#!/bin/bash
# t900 blx04 broker job (from t893's run893.sh): 10Eros-Max v1.0 as sulphur serves it, 10 s (243 frames), 1344x768,
# 8 forwards, one model load; text job (t2v) and image job (fl2v), seeds 0 and 1, arms as blocks
# (test_t900_drive.py): dense, sol22 (Sol preset 10eros-max: tau 1.13, 3 dense steps), sol10 (tau 1.97), sol10np
# (tau 1.97, H3_SOL_POOLED=0), on the snapshot prep900.sh made of the task branch.
#   run900.sh c243   the four arms, both jobs, on the base kernels (ltx-rt with #871's two commits)
#   run900.sh h243   the four arms, text job, on the base kernels and the tree of HEADC: CODE merged with ltx-rt as it
#                    moved during the task (006e48b30d3: #769's LoFi FF up and to_qkv by default; Python only)
#   run900.sh e243   sol22, text job, on the c1 kernels (#904's cut): the "after" clips of #904's e2e pair, whose
#                    "before" clips are c243's f243_t2v sol22 (same seeds)
#   run900.sh x243   the four arms, text job, seeds 2, 3 and 4, on the base kernels (the spec's 5 seeds where a cell is
#                    in doubt: the text cell's audio); once the cell f243_t2v_x is done its clips are linked into
#                    f243_t2v, where the look, the scoring and the audio check list them
# Output: /home/smarton/fasth3/data/t900/out/<cell>/ (<arm>_s<seed>.mp4, .audio.npy, results.jsonl, done);
# job logs in out/batch-<set>/. Ends itself before 600 s. Disk is checked by device-lint before the submit (#804).
# A rerun resumes after the clips kept.
# Exit 0: every cell of the set is done; 7: out of time or a slow cold start, progress kept; else failed.
set -o pipefail
SET=${1:?set}
G=/home/smarton/fasth3/tt-metal; D=$G/tt-project/t900; R=/home/smarton/fasth3/data/t900
W=$R/tree; B=$G/tt-project/worktrees/t900
CODE=b662fa9ea97e268444142c6a0e96a65e4d05694c
HEADC=34080d83c2ff93e0583346a1608af9244f62073e
KS=ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels
T0=$(date +%s); END=$((T0 + 570))
FRAMES=243; SEEDS=0,1
case $SET in
  c243) K=base; PLAN='f243_t2v=dense,sol22,sol10,sol10np;f243_fl2v=dense,sol22,sol10,sol10np';;
  e243) K=c1; PLAN='f243_t2v_c1=sol22';;
  h243) K=base; W=$R/tree_head; CODE=$HEADC; PLAN='f243_t2v_head=dense,sol22,sol10,sol10np';;
  x243) K=base; SEEDS=2,3,4; PLAN='f243_t2v_x=dense,sol22,sol10,sol10np';;
  *) echo "[t900] unknown set $SET"; exit 2;;
esac
S=$R/snap/$K
cells=$(echo "$PLAN" | tr ';' '\n' | sed 's/=.*//')
left_cells() { local c n=0; for c in $cells; do [ -e $R/out/$c/done ] || n=$((n + 1)); done; echo $n; }
gens() { local c n=0; for c in $cells; do [ -f $R/out/$c/results.jsonl ] && n=$((n + $(wc -l < $R/out/$c/results.jsonl))); done; echo $n; }
[ "$(cat $W/COMMIT 2>/dev/null)" = $CODE ] || { echo "[t900] $W is not a snapshot of $CODE"; exit 3; }
DRV=$W/models/tt_dit/tests/models/minimax_h3/test_t900_drive.py
cmp -s $D/test_t900_drive.py $DRV || { echo "[t900] driver in the snapshot is stale: run prep900.sh"; exit 3; }
[ -d $S/$KS ] || { echo "[t900] no runtime root $S: run prep900.sh"; exit 3; }
source $G/python_env/bin/activate
export LD_LIBRARY_PATH=$B/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TT_METAL_HOME=$S TT_METAL_RUNTIME_ROOT=$S TT_METAL_CACHE=$R/jit_$K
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
NEED="$NEED $E/vision_tower $KEYS/key_first.png $KEYS/key_last.png $H3_TRANSFORMER_FILE"
NEED="$NEED $LEAF/TP4_0_SP8_1_mesh4x8_bf16/cache_dict.json"
for f in $NEED; do [ -r $f ] || { echo "[t900] missing $f"; exit 3; }; done
[ "$(left_cells)" != 0 ] || { echo "[t900] every cell of $SET is done already"; echo "T900_EXIT=0"; exit 0; }
OUT=$R/out/batch-$SET; mkdir -p $OUT/home $R/tmp; cd $OUT || exit 3
export HOME=$OUT/home T900_PLAN=$PLAN T900_ROOT=$R/out T900_FRAMES=$FRAMES T900_KEYS=$KEYS T900_KERNELS=$K:$(cut -c1-11 $S/KERNELS)
export T900_DEADLINE=$((END - 40)) T900_JOB=${TT_DEVICE_MCP_JOB_TAG%%-*} T900_SEEDS=$SEEDS
g0=$(gens); left=$((END - $(date +%s)))
echo "[t900] set=$SET plan=$PLAN job=$T900_JOB host=$(hostname) code=$CODE kernels=$T900_KERNELS build=$B $(date -u '+%F %T') UTC" | tee -a run.log
env | grep -E '^(MINIMAX|TT_|HF_|H3_|LTX_|T900|PYTHONPATH)' | sort >> run.log
timeout --foreground -k 10 $((left - 5)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
  --timeout=$((left - 15)) "$DRV" -k test_t900 2>&1 | tee run.last.log; prc=${PIPESTATUS[0]}
cat run.last.log >> run.log
ok=0; [ "$prc" = 0 ] && grep -qE "^=+ 1 passed" run.last.log && ! grep -qE "^=+ .*(failed|error|skipped)" run.last.log && ok=1
todo=$(left_cells); g1=$(gens)
echo "[t900] $SET rc=$prc passed=$ok gens $g0 -> $g1 cells left: $todo job_s=$(($(date +%s) - T0))" | tee -a run.log
if [ $SET = x243 ] && [ -e $R/out/f243_t2v_x/done ]; then
  for f in $R/out/f243_t2v_x/*_s[234].mp4 $R/out/f243_t2v_x/*_s[234].audio.npy; do
    [ ! -e "$f" ] || [ -e $R/out/f243_t2v/${f##*/} ] || ln -s $f $R/out/f243_t2v/; done
  echo "[t900] seeds 2-4 linked into f243_t2v: $(ls $R/out/f243_t2v/*_s[234].mp4 2>/dev/null | wc -l) clips" | tee -a run.log
fi
RC=${prc/#0/6}
if [ $ok = 1 ] && [ "$todo" = 0 ]; then RC=0
elif [ $ok = 1 ]; then RC=7; echo "[t900] out of time, progress kept" | tee -a run.log
# a slow first run on cold kernel caches ends in pytest's timeout: the compiled kernels stay, a rerun goes on
elif [ $(($(date +%s) - T0)) -ge 150 ] && { [ "$prc" = 124 ] || [ "$prc" = 137 ] || grep -qE 'Timeout >[0-9.]+s|\+\+ Timeout \+\+' run.last.log; }; then
  RC=7; echo "[t900] timed out after a long run, caches kept" | tee -a run.log
else
  echo "T900_PYTEST_FAIL rc=$prc: $(grep -m1 -E 'Error|FAILED|Timeout|Traceback' run.last.log | cut -c1-200)" | tee -a run.log
fi
echo "T900_EXIT=$RC"; exit $RC
