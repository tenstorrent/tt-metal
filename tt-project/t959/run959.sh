#!/bin/bash
# t959 blx04 broker job (from t927's run927.sh and t889's run889.sh): the first device check of the reworked H3
# step cache on the exact landing head. One model load per job, 4x8, as sulphur serves H3 (bucketed:
# MINIMAX_H3_DYNAMIC_LENGTH=0, untraced, dense ladder).
#   run959.sh <tree sha12> base <name> <frames> <pairs> <arms>   base MiniMax H3, 50 steps: each pair once per arm
#                                                                (drive959.py)
#   run959.sh <tree sha12> eros <name>                           #889's landing e2e batch, unchanged: 10Eros-Max,
#                                                                10 s, 8 forwards, 3 default and 2 Sol clips
# <pairs>: mode:case:seed,... (cases of t769's cases.json). <arms>: joined by `:`, each `unset` (the switch
# MINIMAX_H3_STEP_CACHE unset, the landing default) or a value of it, with an optional @<x> for a repeat.
# Python: the tree snapshot /home/smarton/fasth3/data/t959/tree-<sha12> (prep959.sh); binaries and device kernels:
# #889's built landing worktree, whose ttnn and tt_metal equal that commit: no new build. Kernel cache: our own.
# Converted weights: base, our own folder per component, each variant a link to #772's entry; eros, #648's folder
# as #889 used it (a cache hit only reads).
# Output: /home/smarton/fasth3/data/t959/out_<name>/ (gen_<tag>.json, sub_<tag>.npy, <tag>.mp4, run.log, `complete`).
# Ends itself before 600 s (T959_BUDGET 570); resumes from its out folder. Disk is checked by device-lint before
# the submit, not here (#804).
# Exit 0: pytest passed (clips may be left: the chain reads `complete` and submits it again); else failed.
set -o pipefail
SNAP=${1:?tree sha12}; MODE=${2:?base or eros}; NAME=${3:?name}
P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t959; D=$P/t959
W=$R/tree-$SNAP; B=$P/worktrees/t889; BUILD=$(cat $P/t889/COMMIT.build)
T0=$(date +%s); END=$((T0 + ${T959_BUDGET:-570}))
die() { echo "[t959] $*"; echo "T959_EXIT=3"; exit 3; }
case $MODE in
  base) FRAMES=${4:?frames}; PAIRS=${5:?pairs}; ARMS=${6:?arms}; SRC=$D/drive959.py; ID="$SNAP base $NAME $FRAMES $PAIRS arms=$ARMS"
    A='(unset|[0-9.e+-]+)(@[a-z0-9]+)?'; [[ $ARMS =~ ^$A(:$A)*$ ]] || die "bad arms $ARMS" ;;
  eros) SRC=$D/drive959_eros.py; ID="$SNAP eros $NAME" ;;
  *) die "mode $MODE is not base or eros" ;;
esac
want=$(cat $W/COMMIT) || die "no tree snapshot at $W"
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
  MINIMAX_H3_AGMM_MODE MINIMAX_H3_FF_UP_MM_FIDELITY MINIMAX_H3_QKV_MM_FIDELITY MINIMAX_H3_AGMM_PIN_5376_5376 \
  MINIMAX_H3_AGMM_PIN_5376_7168 MINIMAX_H3_AGMM_PIN_7168_1344 MINIMAX_H3_MM_HIFI2_EDGE_BLOCKS MINIMAX_H3_STEP_CACHE \
  MINIMAX_H3_LOWRES_STEPS MINIMAX_H3_LORA_PATH MINIMAX_H3_LORA_STRENGTH MINIMAX_H3_VIDEO_SHIFT MINIMAX_H3_AUDIO_SHIFT \
  TT_DIT_CACHE_VERIFY TT_DIT_CACHE_RECLAIM_SUPERSEDED
export MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0
export MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1
CASES=/home/smarton/fasth3/data/t769/cases
for f in $MINIMAX_H3_MODEL_PATH/transformer $CASES/cases.json $B/ttnn/ttnn/_ttnn.so $B/build_Release/lib/_ttnncpp.so \
  $SRC $D/fasth3_ab.py $TT_METAL_CACHE; do [ -r $f ] || die "missing $f"; done
if [ $MODE = base ]; then
  export TT_DIT_CACHE_DIR=$R/dit_cache/all
  X=/home/smarton/fasth3/data/t772/dit_cache/all/minimax-h3; Y=$TT_DIT_CACHE_DIR/minimax-h3
  for c in text_encoder transformer_resident_adaln vae_decoder_t7_h16_w16_pxdenorm \
    vae_encoder_t1_h256_w256_taps1_pxnorm_bfloat16_cin40278e44 audio_decoder_split-full_pack5x2-6x4_pp_act-fused_wp3 vision_tower; do
    mkdir -p $Y/$c
    for v in $X/$c/*; do [ -d "$v" ] || continue; n=$(basename "$v"); [ -e $Y/$c/$n ] || ln -s "$(readlink -f "$v")" $Y/$c/$n; done
  done
  [ -r $Y/transformer_resident_adaln/TP4_0_SP8_1_mesh4x8_bf16/audio_proj_in.bias.tensorbin ] || die "the base transformer's converted weights are not readable under $Y"
else
  export H3_TRANSFORMER_FILE=/home/smarton/models/10eros-max/10Eros_Max_h3_8stepTURBO_beta7_fix1.safetensors
  export H3_TRANSFORMER_LAYOUT=comfy_pruned TT_DIT_CACHE_DIR=/home/smarton/fasth3/data/t648/dit_cache/eros
  [ -e $H3_TRANSFORMER_FILE ] || die "missing $H3_TRANSFORMER_FILE"
fi
OUT=$R/out_$NAME
mkdir -p $OUT/home $R/tmp; cd $OUT || die "no $OUT"
# an out folder belongs to one tree and one set of arms
if [ -e ARM ]; then [ "$(cat ARM)" = "$ID" ] || die "$OUT holds '$(cat ARM)', this job is '$ID'"; else echo "$ID" > ARM; fi
[ ! -e complete ] || { echo "[t959] $OUT/complete exists: nothing to do"; echo "T959_EXIT=0"; exit 0; }
export HOME=$OUT/home T959_OUT=$OUT T959_END=$((END - 45)) T959_CASES=$CASES T959_DIR=$D
[ $MODE != base ] || export T959_FRAMES=$FRAMES T959_PAIRS=$PAIRS T959_ARMS=$ARMS
python -c "import ttnn, models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3 as m, models.tt_dit.utils.dbcache_runner as r
assert ttnn.__file__.startswith('$B/') and m.__file__.startswith('$W/') and r.__file__.startswith('$W/'), (ttnn.__file__, m.__file__, r.__file__)" \
  || die "ttnn is not the built tree's or the model code is not the snapshot's"
# not named test_*.py: pytest runs a file named on its command line, and no other run of that folder collects it
DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t959_$NAME.py
cp $SRC $DRV; trap 'rm -f $DRV' EXIT
left=$((END - $(date +%s)))
echo "[t959] $ID job=${TT_DEVICE_MCP_JOB_TAG%%-*} host=$(hostname) code=$want build=$B@$BUILD $(date '+%F %T %Z')" | tee -a run.log
env | grep -E '^(MINIMAX|TT_|HF_|H3_|LTX_|T959|PYTHONPATH)' | sort >> run.log
timeout --foreground -k 10 $((left - 5)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
  --timeout=$((left - 15)) "$DRV" -k test_t959 2>&1 | tee run.last.log; prc=${PIPESTATUS[0]}
cat run.last.log >> run.log
ok=0; [ "$prc" = 0 ] && grep -qE "^=+ 1 passed" run.last.log && ! grep -qE "^=+ .*(failed|error|skipped)" run.last.log && ok=1
[ $MODE != eros ] || [ $ok != 1 ] || [ ! -e clips.done ] || echo ok > complete
echo "[t959] $ID rc=$prc passed=$ok complete=$([ -e complete ] && echo yes || echo no) $(date '+%F %T %Z')" | tee -a run.log
if [ $ok = 1 ]; then echo "T959_EXIT=0"; exit 0; fi
echo "T959_PYTEST_FAIL rc=$prc: $(grep -m1 -E 'Error|FAILED|Timeout|Traceback' run.last.log | cut -c1-200)" | tee -a run.log
echo "T959_EXIT=${prc/#0/6}"; exit ${prc/#0/6}
