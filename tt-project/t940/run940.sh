#!/bin/bash
# t940 blx04 broker job (from t932's run932.sh and t959's run959.sh): one model load, Mystic Full as sulphur serves
# mode h3-10eros-max-mystic-nt (/home/sulphur/models/v1/v1nm.safetensors, read in place; 50 steps, bucketed,
# untraced, dense ladder), one clip length, the step cache off and on per clip (drive_t940.py). A rerun resumes
# after the clips kept.
#   run940.sh <frames: 158 or 243>      (T940_COMMIT: another snapshot's commit; T940_KEY: another out folder;
#                                        T940_STEM: another file of /home/sulphur/models/v1, e.g. v1nm025)
# Python: the tree snapshot of COMMIT.t940 under /home/smarton/fasth3/data/t940/tree-<sha12> (setup940.sh);
# binaries and device kernels: #889's built landing worktree, whose ttnn and tt_metal equal that commit: no new
# build. Kernel cache: our own copy (setup940.sh). Converted weights: /home/smarton/fasth3/data/t940/dit_cache
# (setup940.sh: a reflink copy of sulphur's leaf; T940_CONVERT=1 lets the job convert there when sulphur has none).
# Output: /home/smarton/fasth3/data/t940/out/f<frames>/; job logs in its batch/.
# Ends itself before 600 s (T940_BUDGET 570). Disk is checked by device-lint before the submit, not here (#804).
# Exit 0: pytest passed (clips may be left: the chain reads the complete marker and submits it again); else failed.
set -o pipefail
FRAMES=${1:?frames}
P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t940; D=$P/t940
B=$P/worktrees/t889; BUILD=$(cat $P/t889/COMMIT.build)
T0=$(date +%s); END=$((T0 + ${T940_BUDGET:-570}))
die() { echo "[t940] $*"; echo "T940_EXIT=3"; exit 3; }
want=$(git -C $B rev-parse "${T940_COMMIT:-$(cat $D/COMMIT.t940)}^{commit}") || die "no commit ${T940_COMMIT:-$(cat $D/COMMIT.t940)}"
W=$R/tree-${want:0:12}
[ "$(cat $W/COMMIT 2>/dev/null)" = "$want" ] || die "no tree snapshot of $want at $W"
git -C $B diff --quiet $want -- ttnn tt_metal || die "ttnn or tt_metal in $B differ from $want"
# the op's device kernels are compiled from $B when the job runs: the host build needs only the rest to be equal
git -C $B diff --quiet $BUILD $want -- ttnn tt_metal ':!ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels' \
  || die "the build ($BUILD) differs from $want in host code"
source /home/smarton/fasth3/tt-metal/python_env/bin/activate
export LD_LIBRARY_PATH=$B/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TT_METAL_HOME=$B PYTHONPATH=$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp HF_HUB_OFFLINE=1
export TT_METAL_CACHE=$R/jit
unset CI LTX_TRACED H3_SOL_ATTN H3_SOL_POOLED H3_SOL_PRESET H3_SOL_TAU H3_SOL_DENSE_STEPS H3_SOL_DENSE_LAYERS H3_SOL_SINKS \
  H3_TRANSFORMER_FILE H3_TRANSFORMER_LAYOUT H3_STEPS MINIMAX_H3_SDPA_MM_FIDELITY MINIMAX_H3_RECAPTURE_KEEPS_AUDIO \
  MINIMAX_H3_DIT_FSDP MINIMAX_H3_TOPOLOGY MINIMAX_H3_ADALN_PRECOMPUTE MINIMAX_H3_ADALN_PRECOMPUTE_ROWS \
  MINIMAX_H3_LOWRES_STEPS MINIMAX_H3_LORA_PATH MINIMAX_H3_LORA_STRENGTH MINIMAX_H3_VIDEO_SHIFT MINIMAX_H3_AUDIO_SHIFT \
  MINIMAX_H3_AGMM_MODE MINIMAX_H3_FF_UP_MM_FIDELITY MINIMAX_H3_QKV_MM_FIDELITY MINIMAX_H3_AGMM_PIN_5376_5376 \
  MINIMAX_H3_AGMM_PIN_5376_7168 MINIMAX_H3_AGMM_PIN_7168_1344 MINIMAX_H3_MM_HIFI2_EDGE_BLOCKS MINIMAX_H3_STEP_CACHE \
  TT_DIT_CACHE_VERIFY TT_DIT_CACHE_RECLAIM_SUPERSEDED
export MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0
export TT_DIT_CACHE_DIR=$R/dit_cache MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1
E=$R/dit_cache/minimax-h3
# looked up at each job start (t997): sulphur keeps a new file in models/v1/staging-m025/ until it deploys it
TF=$(bash $P/t997/where025.sh ${T940_STEM:-v1nm}) || die "no whole ${T940_STEM:-v1nm}.safetensors on this box (t997/where025.sh)"
export H3_TRANSFORMER_FILE=$TF H3_TRANSFORMER_LAYOUT=comfy_pruned
[ -r $H3_TRANSFORMER_FILE ] || die "missing $H3_TRANSFORMER_FILE"
LEAF=$E/comfy_pruned_$(basename $H3_TRANSFORMER_FILE .safetensors)_$(stat -Lc %s $H3_TRANSFORMER_FILE)_resident_adaln/TP4_0_SP8_1_mesh4x8_bf16
CASES=/home/smarton/fasth3/data/t769/cases
NEED="$B/ttnn/ttnn/_ttnn.so $B/build_Release/lib/_ttnncpp.so $MINIMAX_H3_MODEL_PATH/transformer $TT_METAL_CACHE"
NEED="$NEED $E/text_encoder $E/vae_decoder_t7_h16_w16_pxdenorm $E/vision_tower $CASES/cases.json $D/drive_t940.py"
[ "${T940_CONVERT:-0}" = 1 ] || NEED="$NEED $LEAF/cache_dict.json"
for f in $NEED; do [ -r $f ] || die "missing $f"; done
O=$R/out/${T940_KEY:-f$FRAMES}
gens() { { ls $O/gen_*.json 2>/dev/null || true; } | wc -l; }
[ ! -e $O/complete ] || { echo "[t940] f$FRAMES is done already"; echo "T940_EXIT=0"; exit 0; }
OUT=$O/batch; mkdir -p $OUT/home $R/tmp; cd $OUT || die "no $OUT"
export HOME=$OUT/home T940_FRAMES=$FRAMES T940_OUT=$O T940_CASES=$CASES
export T940_END=$((END - 45)) T940_JOB=${TT_DEVICE_MCP_JOB_TAG%%-*}
python -c "import ttnn, models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3 as m, models.tt_dit.utils.dbcache_runner as r
assert ttnn.__file__.startswith('$B/') and m.__file__.startswith('$W/') and r.__file__.startswith('$W/'), (ttnn.__file__, m.__file__, r.__file__)" \
  || die "ttnn is not the built tree's or the model code is not the snapshot's"
# not named test_*.py: pytest runs a file named on its command line, and no other run of that folder collects it
DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t940.py
cp $D/drive_t940.py $DRV; trap 'rm -f $DRV' EXIT
g0=$(gens); left=$((END - $(date +%s)))
echo "[t940] frames=$FRAMES job=$T940_JOB host=$(hostname) code=$want build=$B@$BUILD leaf=$([ -r $LEAF/cache_dict.json ] && echo yes || echo no) $(date '+%F %T %Z')" | tee -a run.log
env | grep -E '^(MINIMAX|TT_|HF_|H3_|LTX_|T940|PYTHONPATH)' | sort >> run.log
timeout --foreground -k 10 $((left - 5)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
  --timeout=$((left - 15)) "$DRV" -k test_t940 2>&1 | tee run.last.log; prc=${PIPESTATUS[0]}
cat run.last.log >> run.log
ok=0; [ "$prc" = 0 ] && grep -qE "^=+ 1 passed" run.last.log && ! grep -qE "^=+ .*(failed|error|skipped)" run.last.log && ok=1
g1=$(gens)
echo "[t940] f$FRAMES rc=$prc passed=$ok gens $g0 -> $g1 done=$([ -e $O/complete ] && echo yes || echo no)" | tee -a run.log
# a passed pytest with clips left is a clean end (out of time): the chain reads the complete marker and submits again
if [ $ok = 1 ]; then echo "T940_EXIT=0"; exit 0; fi
echo "T940_PYTEST_FAIL rc=$prc: $(grep -m1 -E 'Error|FAILED|Timeout|Traceback' run.last.log | cut -c1-200)" | tee -a run.log
echo "T940_EXIT=${prc/#0/6}"; exit ${prc/#0/6}
