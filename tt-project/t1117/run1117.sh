#!/bin/bash
# run1117.sh: task 1117 copy of t1109/run1109.sh. Changes: the data folder is /home/smarton/fasth3/data/t1117; two labels
# more, s000nc (the served Turbo file) and s025nc (the served Mystic 0.25 file), which render case ex4nc: the ex4
# prompt without the words "that highlights the lush potted green plants on the metal shelving in the softly blurred
# background" (cases.json in the data folder holds both prompts, lengths and sha256); the driver is
# t1117/drive_t1117.py, t1109's with one line changed (the case is $T1117_CASE). Fuse script and build are t1109's.
# (The Sol labels' plan of the first hour is still here; the 19:58 PST 12-01 update dropped the Sol rows: not run.)
# run1109.sh <ltx-rt commit> <label> [<budget s, at most 570>|check] [<plan>] [<optional plan>]
# One blx04 broker job of task #1109: one model load, then the plan's clips of case ex4 (start frame only, 10 s,
# 1344x768, sound), each kept as lossless yuv420p frames + waveform (the crf 17 export and the strip: post1109.py).
#   label   weights
#   s0NN    Mystic LoRA at strength 0.NN: the served Turbo file, the LoRA added in memory at load by the driver
#           (fuse1109.py: the plain add that rebuilds the served 0.25 file bit for bit), converted weights never
#           cached (create_cache off), cache folder dit_cache_<label> for the other components
#   s025    the served Mystic 0.25 file as it is        s000   the served Turbo file as it is
#   s000r   the served Turbo file on seeds 45 upward (its own repaint rate at this cell)
#   hf, lx  the HyperFlow 8-forward and the LightX2V 4-forward adapter over the plain H3 transformer, as the tree
#           runs them with nothing set: H3_SOL_ATTN stays unset, so the attention is the tree's own default for
#           the adapter (token mode `t`; the pattern that ran is in the clip's record); a `d` token on these
#           labels asks every step dense by H3_SOL_DENSE_JOB=1 on the request. Their converted weights are read
#           from dit_cache (links to sulphur's and task #772's caches) and never written (create_cache off).
# Attention: H3_SOL_ATTN=0 at load, so every forward is dense (label ending in `sol`: sulphur's worker switches,
# for Sol rows). MINIMAX_H3_LOWRES_STEPS=0 for every label: the tree gives Turbo-digest weights a low-res first
# stage by default at 4 forwards and the Mystic file none; with 0 only strength, forwards and attention differ.
# plan: comma list of f<forwards>-<d|s|t>-s<seed> and `step0` (the relayer's case-1 clip dddd-1344-c1-s42).
# exit: 0 the plan is kept, 7 stopped by the clock or a signal (resumable), 6 the test failed, 2/3 bad input.
set -o pipefail
SHA=${1:?commit}; LABEL=${2:?label}; BUDGET=${3:-570}
START=$(date +%s)
P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t1117; D=$P/t1109
B=$P/worktrees/t889; BUILD=$(cat $P/t889/COMMIT.build)
W=$R/tree-${SHA:0:12}
[ "$BUDGET" = check ] || [ "$BUDGET" -le 570 ] || { echo "T1109_INPUT budget $BUDGET over 570"; exit 2; }
want=$(cat $W/COMMIT 2>/dev/null); [ -n "$want" ] && [ "${want:0:12}" = "${SHA:0:12}" ] || { echo "T1109_INPUT no tree copy of $SHA at $W"; exit 3; }
git -C $B diff --quiet $want -- ttnn tt_metal || { echo "T1109_INPUT build worktree sources differ from $want"; exit 3; }
git -C $B diff --quiet $BUILD $want -- ttnn tt_metal ':!ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels' || { echo "T1109_INPUT the build $BUILD differs from $want outside kernels"; exit 3; }
source /home/smarton/fasth3/tt-metal/python_env/bin/activate
export LD_LIBRARY_PATH=$B/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TT_METAL_HOME=$B PYTHONPATH=$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp HF_HUB_OFFLINE=1 TT_METAL_CACHE=$R/jit
unset CI SLURM_JOB_ID MINIMAX_H3_TOPOLOGY MINIMAX_H3_LINE_FABRIC
unset H3_VAE_TILE_OVERLAP H3_SOL_ATTN H3_SOL_PRESET H3_SOL_TAU H3_SOL_DENSE_STEPS H3_SOL_DENSE_LAYERS H3_SOL_SINKS \
  H3_TRANSFORMER_FILE H3_TRANSFORMER_LAYOUT H3_STEPS MINIMAX_H3_SDPA_MM_FIDELITY MINIMAX_H3_RECAPTURE_KEEPS_AUDIO \
  MINIMAX_H3_DIT_FSDP MINIMAX_H3_ADALN_PRECOMPUTE MINIMAX_H3_ADALN_PRECOMPUTE_ROWS \
  H3_VAE_ASSEMBLE_BESIDE_DECODE H3_SOL_COUNT_LOWRES MINIMAX_H3_LOWRES_STEPS MINIMAX_H3_LOWRES_SCALE \
  TT_DIT_HOST_BUFFER_POOL_MB TT_DIT_HOST_BUFFER_SPARES MINIMAX_H3_LORA_PATH MINIMAX_H3_LORA_STRENGTH \
  MINIMAX_H3_VIDEO_SHIFT MINIMAX_H3_AUDIO_SHIFT MINIMAX_H3_AGMM_MODE MINIMAX_H3_FF_UP_MM_FIDELITY \
  MINIMAX_H3_QKV_MM_FIDELITY MINIMAX_H3_AGMM_PIN_5376_5376 MINIMAX_H3_AGMM_PIN_5376_7168 MINIMAX_H3_AGMM_PIN_7168_1344 \
  MINIMAX_H3_MM_HIFI2_EDGE_BLOCKS MINIMAX_H3_STEP_CACHE TT_DIT_CACHE_VERIFY TT_DIT_CACHE_RECLAIM_SUPERSEDED \
  H3_VAE_DECODER_MM_FIDELITY MINIMAX_H3_FOLD_NORM_WEIGHT LTX_EXPORT_PRESET LTX_EXPORT_CRF LTX_EXPORT_LOSSLESS \
  MINIMAX_H3_SAMPLER H3_SOL_DENSE_JOB H3_SOL_DENSE_STEPS_JOB MINIMAX_H3_REFINE_STEPS MINIMAX_H3_REFINE_DENOISE \
  MINIMAX_H3_LOWRES_UPSCALE MINIMAX_H3_LOWRES_UPSCALER
export MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 \
  MINIMAX_H3_PROMPT_REUSE=0 MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 MINIMAX_H3_LOWRES_STEPS=0 H3_TRANSFORMER_LAYOUT=comfy_pruned
TURBO=/home/sulphur/models/v1/v1t.safetensors; M025=/home/sulphur/models/v1/v1tm025.safetensors
export T1109_LORA=/home/sulphur/models/mystic-h3/MysticXXX_MMH3-V5.safetensors T1109_FUSE=$D/fuse1109.py T1109_STRENGTH=
A=/home/smarton/models/lightx2v-h3-turbo; export T1109_ADAPTER=; TREE=0
SOL=0; W8=${LABEL%sol}; [ "$W8" = "$LABEL" ] || SOL=1
# t1117 (19:58 PST 12-01 update): labels ending in nc render case ex4nc, the ex4 prompt without the plant clause
NC=0; W7=${W8%nc}; [ "$W7" = "$W8" ] || { NC=1; [ $SOL = 0 ] || { echo "T1109_INPUT no sol label of a no-clause label: $LABEL"; exit 2; }; }
export T1117_CASE=ex4; [ $NC = 0 ] || export T1117_CASE=ex4nc
PLAN=f8-d-s42,f8-d-s44; OPT=
case $W8 in
s025 | s025nc) export H3_TRANSFORMER_FILE=$M025 TT_DIT_CACHE_DIR=$R/dit_cache
  LEAF=$R/dit_cache/minimax-h3/comfy_pruned_v1tm025_$(stat -Lc %s $M025 2>/dev/null)_resident_adaln/TP4_0_SP8_1_mesh4x8_bf16/cache_dict.json
  PLAN=f8-d-s42,f8-d-s44,step0; OPT=f8-d-s43,f4-d-s42,f4-d-s44 ;;  # the cells the fused strengths rendered, no more (17:55 PST update)
s000 | s000r | s000nc) export H3_TRANSFORMER_FILE=$TURBO TT_DIT_CACHE_DIR=$R/dit_cache
  LEAF=$R/dit_cache/minimax-h3/comfy_pruned_v1t_$(stat -Lc %s $TURBO 2>/dev/null)_resident_adaln/TP4_0_SP8_1_mesh4x8_bf16/cache_dict.json
  OPT=f8-d-s43,f4-d-s42,f4-d-s44   # the same-box Turbo end of each cell the fused strengths rendered (18:05 PST update)
  # s000r: Turbo's own repaint rate on more seeds (19:00 PST update): 6 seeds, 4 more while time allows (job 042: load
  # 63 s, first clip 36 s, then 17 s a clip); ten clips' lossless frames, 0.38 G each, keep the data folder under 12 G
  [ $W8 != s000r ] || { PLAN=f8-d-s45,f8-d-s46,f8-d-s47,f8-d-s48,f8-d-s49,f8-d-s50; OPT=f8-d-s51,f8-d-s52,f8-d-s53,f8-d-s54; } ;;
s0[0-9][0-9]) export H3_TRANSFORMER_FILE=$TURBO TT_DIT_CACHE_DIR=$R/dit_cache_$W8 T1109_STRENGTH=0.${W8#s0}
  LEAF=$T1109_LORA
  # job 016 (s010) took 278 s of its 600 for the load and two clips: the third seed and two 4-forward cells ride
  # along (not f4-d-s43: five clips' lossless frames, 0.38 G each, keep the data folder under 10 G beside jit's 7.1 G)
  OPT=f8-d-s43,f4-d-s42,f4-d-s44 ;;
hf | lx) [ $SOL = 0 ] || { echo "T1109_INPUT no sol label of an adapter: $LABEL"; exit 2; }
  TREE=1; unset H3_TRANSFORMER_LAYOUT; export TT_DIT_CACHE_DIR=$R/dit_cache
  if [ $W8 = hf ]; then export T1109_ADAPTER=$A/minimax_h3_hyperflow_8step_v1.0.safetensors
    LEAF=transformer_resident_adaln_minimax_h3_hyperflow_8step_v1.0_9297f4505bfd_x1.0
    PLAN=f8-t-s42,f8-t-s44,f8-t-s43; OPT=   # at 10 s with a start frame the tree's default runs HyperFlow all dense
  else export T1109_ADAPTER=$A/minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors
    LEAF=transformer_resident_adaln_minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16_97b775707bb5_x1.0
    PLAN=f4-t-s42,f4-t-s44,f4-t-s43; OPT=f4-d-s42,f4-d-s44   # the default is one dense step, then sparse: the dense ends ride along
  fi
  LEAF=$R/dit_cache/minimax-h3/$LEAF/TP4_0_SP8_1_mesh4x8_bf16/cache_dict.json ;;
*) echo "T1109_INPUT unknown label $LABEL"; exit 2 ;;
esac
if [ $TREE = 1 ]; then :   # H3_SOL_ATTN stays unset: the tree's own default for the adapter
elif [ $SOL = 1 ]; then
  export H3_SOL_ATTN=1 H3_SOL_TAU=1.13 H3_SOL_DENSE_STEPS=3   # sulphur's worker (h3.py SOL_ENV)
  PLAN=f8-s-s42,f8-s-s44,f8-s-s43; OPT=; [ $W8 != s000 ] || OPT=f8-s-s51,f8-s-s53   # t1117: seeds 42-44 are the plan; Turbo also tries the two seeds that repaint all dense
else
  export H3_SOL_ATTN=0
fi
if [ $NC = 1 ]; then  # the seeds that repaint with the full prompt first, then kept ones; seven clips at most a job:
  # their lossless frames (0.38 G each) beside jit (6.9 G) keep the data folder under 10 G
  if [ $W8 = s000nc ]; then PLAN=f8-d-s51,f8-d-s53,f8-d-s54; OPT=f8-d-s45,f8-d-s46,f8-d-s47,f8-d-s48
  else PLAN=f8-d-s42,f8-d-s44,f8-d-s43; OPT=; fi
fi
PLAN=${4:-$PLAN}; [ $# -ge 5 ] && OPT=$5
E=$TT_DIT_CACHE_DIR/minimax-h3
O=$R/out/$LABEL
export T1109_ROOT=$O T1109_LABEL=$LABEL T1109_CASES=$R/cases.json T1109_FRAME=$R/frames/ex4-first.png \
  T1109_STEP0=/home/smarton/fasth3/data/t1066/frames T1109_PLAN=$PLAN T1109_OPT=$OPT
for f in $H3_TRANSFORMER_FILE $T1109_ADAPTER $LEAF $T1109_FUSE $B/ttnn/ttnn/_ttnn.so $B/build_Release/lib/_ttnncpp.so $MINIMAX_H3_MODEL_PATH/transformer \
  $E/text_encoder/TP4_0_SP8_1_mesh4x8_bf16_FSDP $E/vae_decoder_t7_h16_w16_pxdenorm/TP1_0_mesh4x8_fp32_c42e2d98bd5de \
  $E/audio_decoder_split-full_pack5x2-6x4_pp_act-fused_wp3/TP1_0_mesh4x8_fp32 $E/vision_tower/TP4_0_SP8_1_mesh4x8_bf16_c219b85170ae1 \
  $E/vae_encoder_t1_h256_w256_taps1_pxnorm_bfloat16_cin40278e44/TP1_0_mesh4x8_fp32_c438824acc5c7 \
  $T1109_CASES $T1109_FRAME $T1109_STEP0/c1-s42-f0.png $T1109_STEP0/c1-s42-f242.png $TT_METAL_CACHE; do
  [ -e "$f" ] || { echo "T1109_INPUT missing $f"; exit 3; }
done
[ -z "$(find $TT_DIT_CACHE_DIR -maxdepth 4 -xtype l 2>/dev/null | head -1)" ] || { echo "T1109_INPUT broken link under $TT_DIT_CACHE_DIR"; exit 3; }
[ "$BUDGET" != check ] || { echo "T1109 check ok: $LABEL on $SHA, build $BUILD, plan $PLAN, optional ${OPT:-none}, strength ${T1109_STRENGTH:-file}, sol $SOL, adapter ${T1109_ADAPTER:-none}, H3_SOL_ATTN ${H3_SOL_ATTN-unset}, case $T1117_CASE ($(python3 -c 'import json,sys; c=json.load(open(sys.argv[1]))[sys.argv[2]]; print(c["chars"], c["sha256"][:12])' $T1109_CASES $T1117_CASE))"; exit 0; }
DRIVER=$P/t1117/drive_t1117.py   # t1109/drive_t1109.py with one line changed: the case is $T1117_CASE
if [ "${T1109_COLLECT:-}" = 1 ]; then  # CPU only: the driver's imports and names, no device opened
  DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t1109_${LABEL}_collect.py
  cp $DRIVER $DRV; rc=0
  (cd $R/tmp && T1109_ROOT=$R/tmp/collect T1109_DEADLINE=0 python -m pytest -c $W/pytest.ini --rootdir=$W -q -p no:cacheprovider --collect-only "$DRV" -k test_t1109) || rc=$?
  rm -f $DRV; exit $rc
fi
grep -q '^# READY1109' $DRIVER 2>/dev/null || { echo "T1109_INPUT the driver $DRIVER is not ready"; exit 3; }
left=$((START + BUDGET - $(date +%s)))
mkdir -p $O/home $R/tmp; cd $O || exit 3
rm -f $O/stopped
export HOME=$O/home T1109_DEADLINE=$((START + BUDGET - 40)) T1109_JOB=${TT_DEVICE_MCP_JOB_TAG%%-*}
printf '%s=%s\n' LABEL "$LABEL" SHA "$SHA" left "$left" job "$T1109_JOB" cache "$TT_DIT_CACHE_DIR" plan "$PLAN" opt "$OPT" strength "$T1109_STRENGTH" adapter "$T1109_ADAPTER"
DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t1109_${LABEL}_job.py
cp $DRIVER $DRV
timeout --foreground -k 10 $((left - 5)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
  --timeout=$((left - 15)) "$DRV" -k test_t1109 2>&1 | tee run.last.log | tee -a run.log
prc=${PIPESTATUS[0]}
rm -f $DRV
if [ $prc = 0 ] && grep -qE '^=+ 1 passed' run.last.log && ! grep -qE '^=+ .*(failed|error|skipped)' run.last.log; then
  if [ -e $O/done ]; then echo "T1109 $LABEL: ok"; exit 0; fi
  echo "T1109 $LABEL: the test passed but the plan is not all kept ($(cat $O/stopped 2>/dev/null)): resumable"; exit 7
elif [ $prc = 124 ] || [ $prc = 130 ] || [ $prc = 143 ]; then
  echo "T1109 $LABEL: stopped by the clock or a signal (rc $prc): resumable"; exit 7
fi
echo "T1109_PYTEST_FAIL $LABEL rc=$prc"; exit 6
