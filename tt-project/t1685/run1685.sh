#!/bin/bash
# Task 1685: one blx04 broker job = one or more BLOCKS of the HyperFlow Flash 10 s text clip under the streaming profiler,
# each block its own process, on this task's copy of tree a918af9bf47e over task 1442's build B, with the kernels and
# firmware JIT-built from ONE private runtime root S = /home/smarton/fasth3/data/t1685/root (patch1685.py). The arm of a
# block is the pack value the tree copy reads from T1685_PACK_TILES (setup1685.py): the kernel marks are compiled in
# only at 4096 or more, and the kernel packs with the value % 4096. From tt-project/t1496/run1496.sh; the driver and
# the profile hooks are task 1496's files, used read-only. Writes only under /home/smarton/fasth3/data/t1685.
#
# Usage: run1685.sh <budget s, at most 570>|check <label>=<plan> [<label>=<plan> ...]
#   label  ph<j><arm>   j: w = warm-up (the clip stops after forward 1), 1 or 2 = all 6 forwards
#                       arm: m marked (4098), u unmarked (2), p pack arm (64), q fallback pack arm (8)
#          every label: fit512 lengths + MINIMAX_H3_AGMM_TABLE_FLOOR=1 under the streaming profiler (kernel cache jit_prof,
#          ops CSV and zone CSV named by job); the clip stops when the audio section starts; host FIFOs of T1496_FIFO_MB
#          (default 16) MiB. Any other label is refused.
#   plan   the driver's tokens, comma separated; this task: mos-n243-f6-t-s44
# check: CPU only. Prints each block's environment and the pytest command line the job runs, then runs
#   pytest --collect-only of the driver in the tree copy. T1205_COLLECT=1 with a budget does the collect only.
# Blocks run in the order given. Each block leaves two markers a chain can test, named by the broker job:
#   /home/smarton/fasth3/data/t1685/out/<label>/block.<job>.started   written when the block starts
#   /home/smarton/fasth3/data/t1685/out/<label>/block.<job>.rc        the block's exit code: 0 passed (plan kept),
#                                                                     7 resumable (clock, signal), 6 the test failed
# Exit 0: every block kept its plan. 7: resumable (clock, signal, plan not all kept). 6: a test failed. 2/3: bad input.
set -uo pipefail
BUDGET=${1:?budget or check}; shift; [ $# -ge 1 ] || { echo "T1685_INPUT no block"; exit 2; }
START=$(date +%s)
P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t1444; Q=/home/smarton/fasth3/data/t1685; D=$P/t1685; D0=$P/t1496
SHA=a918af9bf47e5077f2d26b62c66bc87dbfeaef59
B=$P/worktrees/t1442-build; BUILD=$(cat $P/t1442/COMMIT.build 2>/dev/null)
[ "$(cat $P/t1442/build1442.done 2>/dev/null)" = 0 ] || { echo "T1685_INPUT task 1442's build is not finished clean"; exit 3; }
W=$Q/tree-${SHA:0:12}
[ "$BUDGET" = check ] || [ "$BUDGET" -le 570 ] || { echo "T1685_INPUT budget $BUDGET over 570"; exit 2; }
want=$(cat $W/COMMIT 2>/dev/null); [ "$want" = "$SHA" ] || { echo "T1685_INPUT no tree copy of $SHA at $W"; exit 3; }
git -C $B diff --quiet $want -- ttnn tt_metal || { echo "T1685_INPUT build worktree sources differ from $want"; exit 3; }
git -C $B diff --quiet $BUILD $want -- ttnn tt_metal ':!ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels' || { echo "T1685_INPUT the build $BUILD differs from $want outside kernels"; exit 3; }
# The private kernel root S (built by the kernel helper from B: symlinks into B, the sdpa kernels folder a patched copy).
# Written last, after S and the header are in place, so root.ok is B's HEAD only when S matches B.
S=$Q/root; HDR=ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels/t1496_prof.hpp
bhead=$(git -C $B rev-parse HEAD 2>/dev/null); rootbad=
[ -n "$bhead" ] && [ "$(cat $Q/root.ok 2>/dev/null)" = "$bhead" ] || rootbad="$Q/root.ok is missing or is not the HEAD of $B (${bhead:0:12})"
[ -n "$rootbad" ] || [ -e "$S/$HDR" ] || rootbad="$S/$HDR does not exist"
if [ -n "$rootbad" ]; then
  if [ "$BUDGET" = check ]; then echo "T1685 check: root not ready ($rootbad): the root guards are skipped in check only"
  else echo "t1685 guard: $rootbad: no job without the patched kernel root"; exit 3; fi
fi
[ -n "$rootbad" ] || grep -q 'SDPA_MIN_BLOCKED_PACK_TILES % 4096' $S/${HDR%/*}/compute/compute_streaming.hpp || { echo "t1685 guard: the root's compute_streaming.hpp lacks the % 4096 line (patch1685.py)"; exit 3; }
grep -q 'T1685_PACK_TILES' $W/models/tt_dit/models/transformers/minimax_h3/attention_minimax_h3.py || { echo "T1685_INPUT the tree copy does not read T1685_PACK_TILES (setup1685.py)"; exit 3; }
mkdir -p $Q/jit_prof $Q/tmp $Q/cwd $Q/out
{ [ ! -e $Q/cwd/ttnn ] && [ ! -e $Q/cwd/tt_metal ]; } || { echo "t1685 guard: $Q/cwd holds a ttnn or tt_metal folder (the JIT searches the working folder before the root)"; exit 3; }
source /home/smarton/fasth3/tt-metal/python_env/bin/activate
export LD_LIBRARY_PATH=$B/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
# Task 840's recipe (exa840.sh root()): TT_METAL_RUNTIME_ROOT and TT_METAL_HOME both name the private root (the JIT builds
# kernels and firmware from it; the profiler's generated/ folder lands in it, not in B), python and libraries stay on B and W.
export TT_METAL_RUNTIME_ROOT=$S TT_METAL_HOME=$S PYTHONPATH=$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 TMPDIR=$Q/tmp HF_HUB_OFFLINE=1
unset CI SLURM_JOB_ID MINIMAX_H3_TOPOLOGY MINIMAX_H3_LINE_FABRIC
unset H3_VAE_TILE_OVERLAP H3_SOL_ATTN H3_SOL_PRESET H3_SOL_TAU H3_SOL_DENSE_STEPS H3_SOL_DENSE_LAYERS H3_SOL_SINKS H3_SOL_POOLED \
  H3_TRANSFORMER_FILE H3_TRANSFORMER_LAYOUT H3_STEPS MINIMAX_H3_SDPA_MM_FIDELITY MINIMAX_H3_RECAPTURE_KEEPS_AUDIO \
  MINIMAX_H3_DIT_FSDP MINIMAX_H3_ADALN_PRECOMPUTE MINIMAX_H3_ADALN_PRECOMPUTE_ROWS \
  H3_VAE_ASSEMBLE_BESIDE_DECODE H3_SOL_COUNT_LOWRES MINIMAX_H3_LOWRES_STEPS MINIMAX_H3_LOWRES_SCALE \
  TT_DIT_HOST_BUFFER_POOL_MB TT_DIT_HOST_BUFFER_SPARES MINIMAX_H3_LORA_PATH MINIMAX_H3_LORA_STRENGTH \
  MINIMAX_H3_VIDEO_SHIFT MINIMAX_H3_AUDIO_SHIFT MINIMAX_H3_AGMM_MODE MINIMAX_H3_FF_UP_MM_FIDELITY \
  MINIMAX_H3_QKV_MM_FIDELITY MINIMAX_H3_AGMM_TABLE_FLOOR MINIMAX_H3_AGMM_PIN_5376_5376 MINIMAX_H3_AGMM_PIN_5376_7168 MINIMAX_H3_AGMM_PIN_7168_1344 \
  MINIMAX_H3_MM_HIFI2_EDGE_BLOCKS MINIMAX_H3_STEP_CACHE TT_DIT_CACHE_VERIFY TT_DIT_CACHE_RECLAIM_SUPERSEDED \
  H3_VAE_DECODER_MM_FIDELITY MINIMAX_H3_FOLD_NORM_WEIGHT LTX_EXPORT_PRESET LTX_EXPORT_CRF LTX_EXPORT_LOSSLESS \
  MINIMAX_H3_SAMPLER H3_SOL_DENSE_JOB H3_SOL_DENSE_STEPS_JOB MINIMAX_H3_REFINE_STEPS MINIMAX_H3_REFINE_DENOISE \
  MINIMAX_H3_LOWRES_UPSCALE MINIMAX_H3_LOWRES_UPSCALER MINIMAX_H3_PROMPT_REUSE MINIMAX_H3_FIRST_LATENT_HOLD \
  MINIMAX_H3_ADALN_MIXED_TILES TT_DIT_SPLIT_LOAD TT_DIT_HOST_WEIGHT_CACHE TT_DIT_WARM_BUILD_ONLY H3_VAE_ENCODER_BF16 \
  MINIMAX_H3_DRAM_PROBE MINIMAX_H3_ALLOW_DOWNLOAD T1474_VSA T1474_LADDER T1205_FIRST T1205_OPT \
  TT_METAL_STREAMING_PROFILER TT_METAL_STREAMING_PROFILER_OPS_CSV TT_METAL_STREAMING_PROFILER_ZONE_CSV \
  TT_METAL_STREAMING_PROFILER_TRACY TTNN_OP_PROFILER TRACY_PORT TT_METAL_DEVICE_PROFILER TT_METAL_STREAMING_PROFILER_FIFO_MB \
  TT_METAL_STREAMING_PROFILER_DRAM_MB TT_METAL_STREAMING_PROFILER_SYNC_EVENTS T1491_PROF_STOP
export MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 \
  MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 TT_DIT_CACHE_DIR=$R/dit_cache MINIMAX_H3_FLASH_PATH=/home/smarton/fasth3/data/flash
DRIVER=$D0/drive_flash1496.py
export T1205_ADAPTER=/home/smarton/models/lightx2v-h3-turbo/minimax_h3_hyperflow_8step_v1.0.safetensors
E=$TT_DIT_CACHE_DIR/minimax-h3
F=$MINIMAX_H3_FLASH_PATH/fl2va_bf16
DIG=$(cat $F/config.json $F/diffusion_pytorch_model.safetensors.index.json | sha256sum | cut -c1-12)
LEAF=$E/transformer_resident_adaln_flash_fl2va_bf16_$DIG/TP4_0_SP8_1_mesh4x8_bf16/cache_dict.json
HLEAF=$E/transformer_resident_adaln_minimax_h3_hyperflow_8step_v1.0_9297f4505bfd_x1.0/TP4_0_SP8_1_mesh4x8_bf16/cache_dict.json
ENC=$E/vae_encoder_t1_h256_w256_taps1_pxnorm_cin14c8c9dc/TP1_0_mesh4x8_fp32_cc8aae6680162
export T1205_CASES=/home/smarton/fasth3/data/t1474/cases.json T1205_FRAME=$R/frames/ex4-first.png T1205_END=$R/frames/ex4-last.png
for f in $T1205_ADAPTER $LEAF $HLEAF $B/ttnn/ttnn/_ttnn.so $B/build_Release/lib/_ttnncpp.so $MINIMAX_H3_MODEL_PATH/text_encoder \
  $E/text_encoder/TP4_0_SP8_1_mesh4x8_bf16_FSDP $E/vae_decoder_t7_h16_w16_pxdenorm/TP1_0_mesh4x8_fp32_c42e2d98bd5de \
  $E/audio_decoder_split-full_pack5x2-6x4_pp_act-fused_wp3/TP1_0_mesh4x8_fp32 $ENC \
  $T1205_CASES $T1205_FRAME $T1205_END $DRIVER $D0/prof1496.py; do
  [ -e "$f" ] || { echo "T1685_INPUT missing $f"; exit 3; }
done
[ -z "$(find $TT_DIT_CACHE_DIR -maxdepth 4 -xtype l 2>/dev/null | head -1)" ] || { echo "T1685_INPUT broken link under $TT_DIT_CACHE_DIR"; exit 3; }
grep -q '^# READY1205' $DRIVER || { echo "T1685_INPUT the driver $DRIVER is not ready"; exit 3; }

arm() {  # the load-time switches of a label, exported (called inside a block's subshell)
  export MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0 TT_METAL_CACHE=$Q/jit_prof
  case $1 in
  ph[w12][mupq]) export T1474_LADDER=fit512 MINIMAX_H3_AGMM_TABLE_FLOOR=1 TT_METAL_STREAMING_PROFILER=1 \
      TT_METAL_STREAMING_PROFILER_OPS_CSV=$Q/out/$1/ops.${T1205_JOB:-nojob}.csv \
      TT_METAL_STREAMING_PROFILER_ZONE_CSV=$Q/out/$1/zones.${T1205_JOB:-nojob}.csv T1491_PROF=$D0/prof1496.py \
      TT_METAL_STREAMING_PROFILER_FIFO_MB=${T1496_FIFO_MB:-16} ;;  # 288 host FIFOs: the close decodes at most 7/8 of them, about 4 s per MiB
  *) return 2 ;;
  esac
  case $1 in ph?m) export T1685_PACK_TILES=4098 ;; ph?u) export T1685_PACK_TILES=2 ;;
    ph?p) export T1685_PACK_TILES=64 ;; ph?q) export T1685_PACK_TILES=8 ;; esac
  # phw<arm> = the build-only warm-up: same switches and kernel cache as every block, the clip stops after forward 1
  case $1 in phw?) export T1496_STOP_STEP=1 ;; *) unset T1496_STOP_STEP ;; esac
  [ -d "$TT_METAL_CACHE" ] || return 3
}
vars() { local n; for n in $(compgen -e | grep -E "$1" | sort); do printf '%s=%s\n' "$n" "${!n}"; done; }
sw() { vars '^(T1685_PACK_TILES|T1496_STOP_STEP|H3_SOL|MINIMAX_H3_(AGMM|QKV|FF_UP|SDPA|STEP_CACHE|ADALN|LOWRES|PROMPT|DYNAMIC)|H3_VAE_DECODER|LTX_TRACED|T1474_LADDER|TT_METAL_STREAMING|TT_METAL_CACHE|TT_METAL_RUNTIME_ROOT|TT_METAL_HOME|T1491_PROF)' | tr '\n' ' '; }

for b in "$@"; do
  L=${b%%=*}; PL=${b#*=}; [ "$L" != "$b" ] && [ -n "$PL" ] || { echo "T1685_INPUT block '$b' is not <label>=<plan>"; exit 2; }
  (arm $L) || { echo "T1685_INPUT unknown label $L or its kernel cache is missing"; exit 2; }
done
jc() {  # jc <seconds left> <driver file>: the words of the job's pytest command (set in JC)
  JC=(timeout --foreground -k 10 $(($1 - 5)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
    --timeout=$(($1 - 15)) "$2" -k test_t1205)
}
if [ "$BUDGET" = check ] || [ "${T1205_COLLECT:-}" = 1 ]; then  # CPU only: the driver's imports and names with the test's own mesh parameters, no device opened
  DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t1205_collect.py
  cp $DRIVER $DRV; rc=0
  for b in "$@"; do
    L=${b%%=*}; PL=${b#*=}
    if [ "$BUDGET" = check ]; then  # the profiled arm as the job sets it, the job's pytest line (570 s budget, job tag "check")
      ( T1205_JOB=check; arm $L; export T1205_SHA=$want T1205_DEADLINE=$((START + 570 - 40)) T1205_JOB HOME=$Q/out/$L/home T1205_ROOT=$Q/out/$L T1205_LABEL=$L T1205_PLAN=$PL
        echo "T1685 check ok: $L on $SHA, build $BUILD, plan $PL, flash leaf $DIG, load switches $(sw)"
        echo "T1685 check env of $L, as the job sets it before pytest starts (job tag check):"
        vars '^(TT_METAL|TT_DIT|TT_VISIBLE|MINIMAX_|H3_|LTX_|T1205_|T1474_|T1491_|T1496_|T1685_|PYTHONPATH$|LD_LIBRARY_PATH$|TMPDIR$|HOME$)' | sed 's/^/  /'
        jc 570 $W/models/tt_dit/tests/models/minimax_h3/drive_t1205_${L}_job.py
        echo "T1685 check pytest line: cd $Q/cwd && $(printf '%q ' "${JC[@]}") 2>&1 | tee $Q/out/$L/run.last.log | tee -a $Q/out/$L/run.log" )
    fi
    # importing ttnn creates build/profiler/ under the runtime root: until S is ready, collect on a throwaway root, never create S
    (arm $L; [ -z "$rootbad" ] || export TT_METAL_RUNTIME_ROOT=$Q/tmp/noroot TT_METAL_HOME=$Q/tmp/noroot
     cd $Q/cwd && T1205_ROOT=$Q/tmp/collect T1205_LABEL=$L T1205_PLAN=$PL T1205_DEADLINE=0 \
      python -m pytest -c $W/pytest.ini --rootdir=$W -q -p no:cacheprovider --collect-only "$DRV" -k test_t1205) || rc=$?
  done
  rm -f $DRV; exit $rc
fi

STOP=; trap 'STOP=1; echo "T1685 signal: no further block starts"' TERM INT
T1205_JOB=${TT_DEVICE_MCP_JOB_TAG:-nojob}; export T1205_SHA=$want T1205_DEADLINE=$((START + BUDGET - 40)) T1205_JOB=${T1205_JOB%%-*}
worst=0
for b in "$@"; do
  L=${b%%=*}; PL=${b#*=}; O=$Q/out/$L
  left=$((START + BUDGET - $(date +%s)))
  if [ -n "$STOP" ] || [ $left -lt 150 ]; then echo "T1685 $L: not started ($left s left${STOP:+, signal}): resumable"; [ $worst = 6 ] || worst=7; continue; fi
  mkdir -p $O/home $Q/tmp $Q/cwd
  rm -f $O/block.$T1205_JOB.rc; echo "$(date +%s) left $left plan $PL" > $O/block.$T1205_JOB.started
  (
    arm $L; cd $Q/cwd || exit 3  # an empty folder: the JIT searches the working folder before the root, so no ttnn/ here
    rm -f $O/stopped $O/done
    export HOME=$O/home T1205_ROOT=$O T1205_LABEL=$L T1205_PLAN=$PL
    echo "T1685 load start $L: $(uptime | sed 's/^ *//')"; echo "$T1205_JOB start $(date +%s) $(cut -d' ' -f1-3 /proc/loadavg)" >> $O/load.txt
    printf '%s=%s\n' LABEL "$L" SHA "$SHA" left "$left" job "$T1205_JOB" cache "$TT_DIT_CACHE_DIR" plan "$PL" load_switches "$(sw)"
    DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t1205_${L}_job.py
    cp $DRIVER $DRV
    hb=
    if [ -n "${TT_METAL_STREAMING_PROFILER_OPS_CSV:-}" ]; then  # the CSV is written at mesh close, minutes with no other output
      ( while sleep 30; do echo "T1685 watch $(date +%T): ops csv $(stat -c %s "$TT_METAL_STREAMING_PROFILER_OPS_CSV" 2>/dev/null || echo 0) bytes, zone csv $(stat -c %s "${TT_METAL_STREAMING_PROFILER_ZONE_CSV:-/nonexistent}" 2>/dev/null || echo 0) bytes"; done ) &
      hb=$!
    fi
    jc $left "$DRV"
    "${JC[@]}" 2>&1 | tee $O/run.last.log | tee -a $O/run.log
    prc=${PIPESTATUS[0]}
    [ -z "$hb" ] || kill $hb 2>/dev/null
    rm -f $DRV
    echo "T1685 load end $L: $(uptime | sed 's/^ *//')"; echo "$T1205_JOB end $(date +%s) $(cut -d' ' -f1-3 /proc/loadavg)" >> $O/load.txt
    if [ $prc = 0 ] && grep -qE '^=+ 1 passed' $O/run.last.log && ! grep -qE '^=+ .*(failed|error|skipped)' $O/run.last.log; then
      if [ -e $O/done ]; then echo "T1685 $L: ok"; exit 0; fi
      echo "T1685 $L: the test passed but the plan is not all kept ($(cat $O/stopped 2>/dev/null)): resumable"; exit 7
    elif [ $prc = 124 ] || [ $prc = 130 ] || [ $prc = 143 ]; then
      echo "T1685 $L: stopped by the clock or a signal (rc $prc): resumable"; exit 7
    elif grep -aqE 'Failed: Timeout \(>[0-9.]+s\) from pytest-timeout' $O/run.last.log && grep -aqE '(^|[^0-9])1 failed' $O/run.last.log && ! grep -aqE '[0-9]+ error' $O/run.last.log; then
      echo "T1685 $L: cut by the test's own timeout (rc $prc): resumable"; exit 7
    fi
    echo "T1685 $L: the test failed (rc $prc)"; exit 6
  )
  rc=$?
  echo $rc > $O/block.$T1205_JOB.rc
  [ $rc = 0 ] || { [ $rc = 7 ] && [ $worst != 6 ] && worst=7 || worst=6; }
  [ $rc != 6 ] || break
done
echo "T1685 job: exit $worst"
exit $worst
