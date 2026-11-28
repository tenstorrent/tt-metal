#!/bin/bash
# t926 blx04 broker job (from t890's run890.sh and t925's run925.sh): the 10 s clip A/B of the sparse ring SDPA's
# balance planning. 10Eros-Max v1.0 Turbo as sulphur serves it (/home/sulphur/models/v1/v1t.safetensors, read in
# place), Sol-Attn on (H3_SOL_ATTN=1 H3_SOL_TAU=1.13), 10 s (243 frames), 8 forwards, drive926.py, on the t926 worktree
# and its own build (build926.sh). Two arms, each its own model load, process and kernel cache, so one block a job:
#   serial   TT_T926_PLAN_SERIAL=1       cache $R/cache-clip-serial
#   group    the new planning, plus the lines of tt-project/t926/best.env if there is one (this arm only)
# Blocks run in the order of T926_BLOCKS (default "serial group"; "serial group group serial" for an ABBA order, set
# in a manual run), each with T926_CLIPS timed clips (default 12; seeds 0, 1, ...: the same in every arm). A job runs the first block that is
# not complete, as many of its clips as fit before its own deadline (570 s after the start), and ends; the next job
# resumes it with one model load more (about 100 s) and two untimed clips in front. Nothing is exported.
#   clip926.sh
# Output: /home/smarton/fasth3/data/t926/clip/results.jsonl (one line a clip), job logs in clip/batch/.
# Exit 0: every block is complete; 7: this job ended with blocks or clips left (out of time, or a cold kernel compile
# that ran into the time limit: the compiled kernels stay), progress kept; 6: pytest failed; 3: a file is missing.
# No timeout wrapper: pytest's --timeout ends the test, the broker's 600 s is the last guard.
set -o pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t926; D=$P/t926; W=$P/worktrees/t926
T0=$(date +%s); END=$((T0 + 570))
BLOCKS=${T926_BLOCKS:-serial group}; CLIPS=${T926_CLIPS:-12}
O=$R/clip; RES=$O/results.jsonl
source /home/smarton/fasth3/tt-metal/python_env/bin/activate
export LD_LIBRARY_PATH=$W/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TT_METAL_HOME=$W TT_METAL_RUNTIME_ROOT=$W PYTHONPATH=$W:$W/ttnn:$W/tools PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp HF_HUB_OFFLINE=1
unset H3_SOL_ATTN H3_SOL_PRESET H3_SOL_TAU H3_SOL_DENSE_STEPS H3_SOL_DENSE_LAYERS H3_SOL_SINKS H3_TRANSFORMER_FILE \
  H3_TRANSFORMER_LAYOUT MINIMAX_H3_SDPA_MM_FIDELITY MINIMAX_H3_RECAPTURE_KEEPS_AUDIO MINIMAX_H3_DIT_FSDP MINIMAX_H3_TOPOLOGY \
  MINIMAX_H3_ADALN_PRECOMPUTE MINIMAX_H3_ADALN_PRECOMPUTE_ROWS SLURM_JOB_ID H3_VAE_ASSEMBLE_BESIDE_DECODE \
  MINIMAX_H3_LOWRES_STEPS MINIMAX_H3_LOWRES_SCALE TT_DIT_HOST_BUFFER_POOL_MB TT_DIT_HOST_BUFFER_SPARES \
  MINIMAX_H3_LORA_PATH MINIMAX_H3_LORA_STRENGTH MINIMAX_H3_VIDEO_SHIFT MINIMAX_H3_AUDIO_SHIFT \
  TT_METAL_CACHE TT_T926_PLAN_SERIAL TT_T926_STATIC_SLACK CI TT_METAL_DEVICE_PROFILER TT_METAL_PROFILER_DIR TT_METAL_WATCHER
for v in $(env | sed -n 's/^\(H3_SOL_[A-Z0-9_]*\)=.*/\1/p'); do unset $v; done
export MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0
export TT_DIT_CACHE_DIR=$R/dit_cache MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1
# 10Eros-Max v1.0 Turbo, the file sulphur serves, read in place
export H3_TRANSFORMER_FILE=/home/sulphur/models/v1/v1t.safetensors H3_TRANSFORMER_LAYOUT=comfy_pruned
# converted weights: links to the entries #828 made (the model code of this tree is #925's), no conversion
E=$R/dit_cache/minimax-h3; S=/home/smarton/fasth3/data/t828/dit_cache/minimax-h3
mkdir -p $E $R/tmp $O/batch || exit 3
for e in audio_decoder_split-full_pack5x2-6x4_pp_act-fused_wp3 comfy_pruned_v1t_40222982712_resident_adaln text_encoder \
  vae_decoder_t7_h16_w16_pxdenorm; do
  [ -d $S/$e ] || { echo "[t926] missing $S/$e"; exit 3; }
  ln -sfn $S/$e $E/$e
done
LEAF=$E/comfy_pruned_$(basename $H3_TRANSFORMER_FILE .safetensors)_$(stat -Lc %s $H3_TRANSFORMER_FILE)_resident_adaln
NEED="$W/ttnn/ttnn/_ttnn.so $W/build_Release/lib/_ttnncpp.so $D/COMMIT.t926 $W/pytest.ini $MINIMAX_H3_MODEL_PATH/transformer"
NEED="$NEED $E/text_encoder $E/vae_decoder_t7_h16_w16_pxdenorm $E/audio_decoder_split-full_pack5x2-6x4_pp_act-fused_wp3"
NEED="$NEED $H3_TRANSFORMER_FILE $LEAF/TP4_0_SP8_1_mesh4x8_bf16/cache_dict.json $P/t863/prompts.json $D/drive926.py $D/fasth3_ab.py"
for f in $NEED; do [ -r $f ] || { echo "[t926] missing $f"; exit 3; }; done
timed() { grep -cF "{\"arm\": \"$1\", \"block\": $2, \"kind\": \"timed\"," $RES 2>/dev/null || true; }
# the first block that is not complete
b=0; arm=; blk=; left_blocks=
for a in $BLOCKS; do
  b=$((b + 1)); n=$(timed $a $b); n=${n:-0}
  [ "$n" -ge $CLIPS ] && continue
  left_blocks="$left_blocks b${b}_$a($n/$CLIPS)"
  [ -n "$arm" ] || { arm=$a; blk=$b; }
done
[ -n "$arm" ] || { echo "[t926] every block is complete"; echo "T926_CLIP_EXIT=0"; exit 0; }
export TT_METAL_CACHE=$R/cache-clip-$arm
case $arm in
  serial) export TT_T926_PLAN_SERIAL=1;;
  group)  # the optional best.env: KEY=VALUE lines, for this arm only
    if [ -r $D/best.env ]; then
      while IFS= read -r line; do
        line=${line%%#*}; line=$(echo $line)
        [ -z "$line" ] && continue
        [[ $line =~ ^[A-Z][A-Z0-9_]*=[A-Za-z0-9_./:+-]*$ ]] || { echo "[t926] best.env: not KEY=VALUE: $line"; exit 3; }
        export "$line"
      done < $D/best.env
    fi;;
  *) echo "[t926] unknown arm $arm"; exit 3;;
esac
mkdir -p $TT_METAL_CACHE $O/batch/home; cd $O/batch || exit 3
export HOME=$O/batch/home T926_ROOT=$O T926_PROMPTS=$P/t863/prompts.json T926_DIR=$D T926_FRAMES=243
export T926_CLIP_ARM=$arm T926_BLOCK=$blk T926_CLIPS=$CLIPS T926_DEADLINE=$((END - 40)) T926_JOB=${TT_JOB_ID:-${TT_DEVICE_MCP_JOB_TAG%%-*}}
# not named test_*.py: pytest runs a file named on its command line, and no other run of that folder collects it
DRV=$W/models/tt_dit/tests/models/minimax_h3/drive926.py
cp $D/drive926.py $DRV; trap 'rm -f $DRV' EXIT
trap 'exit 143' TERM INT
built=$(cat $D/COMMIT.t926)
echo "[t926] job=$T926_JOB host=$(hostname -s) arm=$arm block=$blk clips=$CLIPS blocks left:$left_blocks head=$(git -C $W rev-parse --short HEAD) built=${built:0:11} src_changes_since_build=$(git -C $W diff --name-only $built -- ttnn/cpp tt_metal 2>/dev/null | wc -l) cache=$TT_METAL_CACHE load=$(cut -d' ' -f1-3 /proc/loadavg) $(date -u '+%F %T') UTC" | tee -a run.log
env | grep -E '^(MINIMAX|TT_|HF_|H3_|T926|PYTHONPATH)' | sort >> run.log
cold=yes; [ -e $TT_METAL_CACHE/warm ] && cold=no
g0=$(grep -c . $RES 2>/dev/null); g0=${g0:-0}; k0=$(timed $arm $blk); k0=${k0:-0}
left=$((END - $(date +%s)))
python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider --timeout=$((left - 15)) "$DRV" -k test_t926 \
  2>&1 | tee run.last.log; prc=${PIPESTATUS[0]}
cat run.last.log >> run.log
ok=0; [ "$prc" = 0 ] && grep -qE "^=+ 1 passed" run.last.log && ! grep -qE "^=+ .*(failed|error|skipped)" run.last.log && ok=1
g1=$(grep -c . $RES 2>/dev/null); g1=${g1:-0}; k1=$(timed $arm $blk); k1=${k1:-0}
# every block complete?
b=0; todo=0; for a in $BLOCKS; do b=$((b + 1)); n=$(timed $a $b); [ "${n:-0}" -ge $CLIPS ] || todo=$((todo + 1)); done
echo "[t926] arm=$arm block=$blk rc=$prc passed=$ok clips $g0 -> $g1 timed $k0 -> $k1 of $CLIPS blocks left: $todo job_s=$(($(date +%s) - T0))" | tee -a run.log
[ $g1 -le $g0 ] || touch $TT_METAL_CACHE/warm   # a clip ran: the kernels are compiled
RC=${prc/#0/6}
if [ $ok = 1 ] && [ "$todo" = 0 ]; then RC=0
elif [ $ok = 1 ]; then RC=7; echo "[t926] out of time or the block is done: the next job goes on" | tee -a run.log
# a slow first run on a cold kernel cache ends in pytest's timeout: the compiled kernels stay, a rerun goes on
elif [ $(($(date +%s) - T0)) -ge 150 ] && { [ "$prc" = 124 ] || [ "$prc" = 137 ] || grep -qE 'Timeout >[0-9.]+s|\+\+ Timeout \+\+' run.last.log; }; then
  RC=7; echo "[t926] timed out after a long run (cold=$cold), caches kept" | tee -a run.log
else
  echo "T926_PYTEST_FAIL rc=$prc: $(grep -m1 -E 'Error|FAILED|Timeout|Traceback' run.last.log | cut -c1-200)" | tee -a run.log
fi
echo "T926_CLIP_EXIT=$RC"; exit $RC
