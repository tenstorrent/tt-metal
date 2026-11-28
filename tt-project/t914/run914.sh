#!/bin/bash
# t914 blx04 broker job, batched (from t908's run908.sh): one model load.
#   run914.sh dump   HyperFlow as sulphur serves it, 2 seeds at 243 frames: the latents each clip hands the VAE
#                    (dump_t914.py), on the snapshot of #880's branch head that #908's HyperFlow jobs ran
#   run914.sh vae    VAE-only: the saved 10Eros and HyperFlow latents decoded in the default, o32, lofi and both
#                    arms, planes saved and the decode timed (drive_t914.py), on the snapshot of this task's head
# A rerun resumes after what is saved. Python comes from the snapshots prep914.sh made; the binaries from #772's
# built tree, whose ttnn and tt_metal equal both commits: no new build. Kernel cache: #772's. Converted HyperFlow
# weights: links to #828's. Output: /home/smarton/fasth3/data/t914/{lat,out}. Ends itself before 600 s (T914_BUDGET
# 570). Disk is checked by device-lint before the submit, not here (#804).
# Exit 0: pytest passed (work may be left: the chain reads the done marker and submits it again); else failed.
set -o pipefail
MODE=${1:?dump or vae}
P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t914; C=/home/smarton/fasth3/data/t772; D=$P/t914
B=$P/worktrees/t772
case $MODE in
  dump) W=$R/tree-hf; SRC=dump_t914.py; TEST=test_t914_dump; MARK=$R/lat/done;;
  vae) W=$R/tree; SRC=drive_t914.py; TEST=test_t914_vae; MARK=$R/out/done;;
  *) echo "[t914] unknown mode $MODE"; exit 2;;
esac
T0=$(date +%s); END=$((T0 + ${T914_BUDGET:-570}))
want=$(cat $W/COMMIT 2>/dev/null) || { echo "[t914] no snapshot in $W: run prep914.sh"; exit 3; }
git -C $B diff --quiet $want -- ttnn tt_metal || { echo "[t914] ttnn or tt_metal in $B differ from $want"; exit 3; }
source /home/smarton/fasth3/tt-metal/python_env/bin/activate
export LD_LIBRARY_PATH=$B/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TT_METAL_HOME=$B PYTHONPATH=$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp HF_HUB_OFFLINE=1
export TT_METAL_CACHE=$C/jit
unset H3_TRANSFORMER_FILE H3_TRANSFORMER_LAYOUT MINIMAX_H3_SDPA_MM_FIDELITY MINIMAX_H3_RECAPTURE_KEEPS_AUDIO \
  MINIMAX_H3_DIT_FSDP MINIMAX_H3_TOPOLOGY MINIMAX_H3_ADALN_PRECOMPUTE MINIMAX_H3_ADALN_PRECOMPUTE_ROWS \
  MINIMAX_H3_LOWRES_STEPS MINIMAX_H3_LORA_PATH MINIMAX_H3_LORA_STRENGTH MINIMAX_H3_VIDEO_SHIFT MINIMAX_H3_AUDIO_SHIFT
for v in $(env | sed -n 's/^\(H3_SOL_[A-Z0-9_]*\|H3_VAE_[A-Z0-9_]*\)=.*/\1/p'); do unset $v; done
export MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3
NEED="$B/ttnn/ttnn/_ttnn.so $B/build_Release/lib/_ttnncpp.so $MINIMAX_H3_MODEL_PATH/vae $D/$SRC $D/fasth3_ab.py"
if [ $MODE = dump ]; then
  export MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 TT_DIT_CACHE_DIR=$R/dit_cache MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1
  E=$R/dit_cache/minimax-h3
  export T914_LORA=/home/smarton/models/lightx2v-h3-turbo/minimax_h3_hyperflow_8step_v1.0.safetensors
  NEED="$NEED $T914_LORA $MINIMAX_H3_MODEL_PATH/transformer $E/text_encoder $E/vae_decoder_t7_h16_w16_pxdenorm"
  NEED="$NEED $E/transformer_resident_adaln_minimax_h3_hyperflow_8step_v1.0_9297f4505bfd_x1.0/TP4_0_SP8_1_mesh4x8_bf16/cache_dict.json"
else
  for s in 0 1 2 3 4; do NEED="$NEED /home/smarton/fasth3/data/t792/lat/c14_s$s.pt"; done
fi
for f in $NEED; do [ -r $f ] || { echo "[t914] missing $f"; exit 3; }; done
[ ! -e $MARK ] || { echo "[t914] $MODE is done already"; echo "T914_EXIT=0"; exit 0; }
OUT=$R/out/batch-$MODE; mkdir -p $OUT/home $R/tmp $R/lat; cd $OUT || exit 3
export HOME=$OUT/home T914_OUT=$R/out T914_HF_LAT=$R/lat T914_EROS_LAT=/home/smarton/fasth3/data/t792/lat
export T914_DIR=$D T914_DEADLINE=$((END - 40)) T914_JOB=${TT_DEVICE_MCP_JOB_TAG%%-*}
# not named test_*.py: pytest runs a file named on its command line, and no other run of that folder collects it
DRV=$W/models/tt_dit/tests/models/minimax_h3/$SRC
cp $D/$SRC $DRV; trap 'rm -f $DRV' EXIT
left=$((END - $(date +%s)))
echo "[t914] mode=$MODE job=$T914_JOB host=$(hostname) code=$want build=$B $(date -u '+%F %T') UTC" | tee -a run.log
env | grep -E '^(MINIMAX|TT_|HF_|H3_|LTX_|T914|PYTHONPATH)' | sort >> run.log
timeout --foreground -k 10 $((left - 5)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
  --timeout=$((left - 15)) "$DRV" -k $TEST 2>&1 | tee run.last.log; prc=${PIPESTATUS[0]}
cat run.last.log >> run.log
ok=0; [ "$prc" = 0 ] && grep -qE "^=+ 1 passed" run.last.log && ! grep -qE "^=+ .*(failed|error|skipped)" run.last.log && ok=1
echo "[t914] $MODE rc=$prc passed=$ok done=$([ -e $MARK ] && echo yes || echo no)" | tee -a run.log
# a passed pytest with work left is a clean end (out of time): the chain reads the done marker and submits again
if [ $ok = 1 ]; then
  # once, behind the finished arms: the code branch's own device test of the packed spare columns (bitwise against
  # one chunk per wave, stub decoder); its result is read from stitch.rc and never changes this job's exit code
  left=$((END - $(date +%s)))
  if [ $MODE = vae ] && [ ! -e $R/out/stitch.rc ] && [ $left -ge 150 ] && { [ -e $R/out/done ] || [ -e $R/out/done.eros ]; }; then
    timeout --foreground -k 10 $((left - 5)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
      --timeout=$((left - 15)) $W/models/tt_dit/tests/models/minimax_h3/test_stitch_device_minimax_h3.py \
      -k test_packed_spare_columns_match_one_chunk_per_wave_bitwise > $R/out/stitch.log 2>&1; echo $? > $R/out/stitch.rc
    echo "[t914] stitch test rc=$(cat $R/out/stitch.rc): $(grep -E '^=+ .*(passed|failed|error)' $R/out/stitch.log | tail -1)" | tee -a run.log
  fi
  echo "T914_EXIT=0"; exit 0
fi
echo "T914_PYTEST_FAIL rc=$prc: $(grep -m1 -E 'Error|FAILED|Timeout|Traceback' run.last.log | cut -c1-200)" | tee -a run.log
echo "T914_EXIT=${prc/#0/6}"; exit ${prc/#0/6}
