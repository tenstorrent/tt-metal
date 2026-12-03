#!/bin/bash
# run1196.sh <commit> lx.d <budget s, at most 570>|check <plan>
# One blx04 broker job of task #1196: one model load, the plan's arms (drive_t1196.py: the LightX2V text clip c4
# seed 42 at 448x256, 124 frames, from the start noise of the CPU reference r3 with the authors' prompt_embeds, once
# per arm of attention settings), kept in /home/smarton/fasth3/data/t1196/out/lx.d/.
# The tree, build, caches and switches are those of blx04 job 274 (task #1161, run1161.sh): ltx-rt tree <commit>
# (data/t1196/tree-<sha12>, a copy of task #1124's git archive; the kernel cache data/t1196/jit is a copy too, so the
# arms' new kernels are written here) on the build of worktrees/t889, with every speed default of ours
# switched back: Sol-Attn off, no low-res first forwards, accurate matmul mode with QKV / FF-up / SDPA matmuls hifi4,
# step cache off, AdaLN precompute off, VAE decoder matmuls HiFi4; and MINIMAX_H3_DYNAMIC_LENGTH=0, LTX_TRACED=1,
# MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1, MINIMAX_H3_PROMPT_REUSE=0.
# The driver is copied into the tree copy as an extra test file and removed again.
# An arm that ended the process (the driver's time limit for one arm, or a crash) is recorded here as refused, with
# the arm that holds its setting.
# exit: 0 every arm of the plan is decided (kept or refused), 7 stopped by the clock or a signal, or arms are left after
# a refusal (resumable), 6 the test failed, 2/3 bad input.
set -o pipefail
SHA=${1:?commit}; LABEL=${2:?label}; BUDGET=${3:-570}; PLAN=${4:?plan}
START=$(date +%s)
P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t1196; S=/home/smarton/fasth3/data/t1124; D=$P/t1196
M=/home/smarton/models/minimax-h3; A=/home/smarton/models/lightx2v-h3-turbo
die() { echo "T1196_INPUT $*"; exit 3; }
[ "$BUDGET" = check ] || [ "$BUDGET" -le 570 ] || { echo "T1196_INPUT budget $BUDGET over 570"; exit 2; }
[ "$LABEL" = lx.d ] || { echo "T1196_INPUT unknown label $LABEL"; exit 2; }
ADAPTER=$A/minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors
LEAF=transformer_resident_adaln_minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16_97b775707bb5_x1.0
source /home/smarton/fasth3/tt-metal/python_env/bin/activate || die "no python_env"
unset CI SLURM_JOB_ID LTX_TRACED
for v in $(env | grep -oE '^(H3_|MINIMAX_H3_|TT_DIT_|LTX_EXPORT_)[A-Za-z0-9_]*'); do unset "$v"; done
NEED="$D/drive_t1196.py $S/c4-prompt.txt $S/ref-r3/text-state.pt $S/ref-r3/noise-video.pt $S/ref-r3/noise-audio.pt $ADAPTER
  $M/transformer/diffusion_pytorch_model.safetensors.index.json $M/text_encoder $M/vae $M/audio_vae $M/tokenizer"
mkdir -p $R/tmp || die "cannot write under $R"
B=$P/worktrees/t889; BUILD=$(cat $P/t889/COMMIT.build 2>/dev/null); W=$R/tree-${SHA:0:12}; E=$S/dit_cache/minimax-h3
[ "$(cat $W/COMMIT 2>/dev/null)" = "$SHA" ] || die "no tree of $SHA at $W"
[ -n "$BUILD" ] || die "no build commit of worktrees/t889"
git -C $B diff --quiet "$SHA" -- ttnn tt_metal || die "the build worktree's ttnn or tt_metal differs from $SHA"
git -C $B diff --quiet "$BUILD" "$SHA" -- ttnn tt_metal ':!ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels' || die "the build $BUILD differs from $SHA outside the kernels"
export TT_METAL_CACHE=$R/jit MINIMAX_H3_MODEL_PATH=$M TT_DIT_CACHE_DIR=$S/dit_cache
export MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 MINIMAX_H3_PROMPT_REUSE=0
export H3_SOL_ATTN=0 MINIMAX_H3_LOWRES_STEPS=0 MINIMAX_H3_AGMM_MODE=accurate MINIMAX_H3_QKV_MM_FIDELITY=hifi4 \
  MINIMAX_H3_FF_UP_MM_FIDELITY=hifi4 MINIMAX_H3_SDPA_MM_FIDELITY=hifi4 MINIMAX_H3_STEP_CACHE=0 MINIMAX_H3_ADALN_PRECOMPUTE=0 \
  H3_VAE_DECODER_MM_FIDELITY=HiFi4
NEED="$NEED $TT_METAL_CACHE $E/$LEAF/TP4_0_SP8_1_mesh4x8_bf16/cache_dict.json $E/text_encoder/TP4_0_SP8_1_mesh4x8_bf16_FSDP
  $E/vae_decoder_t7_h16_w16_pxdenorm/TP1_0_mesh4x8_fp32_c42e2d98bd5de $E/audio_decoder_split-full_pack5x2-6x4_pp_act-fused_wp3/TP1_0_mesh4x8_fp32"
[ -z "$(find $S/dit_cache -xtype l 2>/dev/null | head -1)" ] || die "a broken link under $S/dit_cache"
export LD_LIBRARY_PATH=$B/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TT_METAL_HOME=$B PYTHONPATH=$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp HF_HUB_OFFLINE=1
for f in $NEED $B/ttnn/ttnn/_ttnn.so $B/build_Release/lib/_ttnncpp.so; do [ -e "$f" ] || die "missing $f"; done
O=$R/out/$LABEL
export T1196_ROOT=$O T1196_LABEL=$LABEL T1196_SHA=$SHA T1196_PLAN=$PLAN
DRIVER=$D/drive_t1196.py; TESTS=$W/models/tt_dit/tests/models/minimax_h3
if [ "$BUDGET" = check ]; then echo "T1196 check ok: $LABEL on ltx-rt $SHA, plan $PLAN"; exit 0; fi
if [ "${T1196_COLLECT:-}" = 1 ]; then  # CPU only: the driver's imports and names, no device opened
  DRV=$TESTS/drive_t1196_collect_${LABEL/./}.py
  cp $DRIVER $DRV; rc=0
  (cd $R/tmp && T1196_ROOT=$R/tmp/collect T1196_DEADLINE=0 python -m pytest -c $W/pytest.ini --rootdir=$W -q -p no:cacheprovider --collect-only "$DRV" -k test_t1196) || rc=$?
  rm -f $DRV; exit $rc
fi
left=$((START + BUDGET - $(date +%s)))
mkdir -p $O/home; cd $O || exit 3
rm -f $O/stopped $O/done
export HOME=$O/home T1196_DEADLINE=$((START + BUDGET - 40)) T1196_JOB=${TT_DEVICE_MCP_JOB_TAG%%-*}
printf '%s=%s\n' LABEL "$LABEL" SHA "$SHA" left "$left" job "$T1196_JOB" cache "$TT_DIT_CACHE_DIR" plan "$PLAN" \
  switches "$(env | grep -E '^(H3_|MINIMAX_H3_|TT_DIT_|LTX_)' | sort | tr '\n' ' ')"
DRV=$TESTS/drive_t1196_job_${LABEL/./}.py
cp $DRIVER $DRV || die "cannot copy the driver"
trap 'rm -f $DRV' EXIT
timeout --foreground -k 10 $((left - 5)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
  --timeout=$((left - 15)) "$DRV" -k test_t1196 2>&1 | tee run.last.log | tee -a run.log
prc=${PIPESTATUS[0]}
rm -f $DRV
# an arm that ended the process: refused, with the arm that holds its setting (the driver's own rule)
MOP=$(python -I - "$O" "$LABEL" "$PLAN" "$T1196_JOB" <<'PY'
import json, re, sys
from pathlib import Path
o, label, plan, job = Path(sys.argv[1]), sys.argv[2], sys.argv[3].split(","), sys.argv[4]
sets = {"arm0": set(), "arm1": {"to_out"}, "arm2": {"sdpa"}, "arm3": {"to_out", "sdpa"}}
log = (o / "run.last.log").read_text(errors="replace") if (o / "run.last.log").exists() else ""
crash = re.search(r"Fatal Python error: [A-Za-z ]+", log)
name = lambda arm: f"{label}-c4-s42-{arm}"
refused = lambda arm: (o / f"{name(arm)}.refused.json").exists()
decided = lambda arm: (o / f"{name(arm)}.json").exists() or refused(arm)
def refuse(arm, why, **more):
    rec = {"job": job, "label": label, "name": name(arm), "arm": arm, "settings": sorted(sets[arm]), "why": why, **more}
    (o / f"{name(arm)}.refused.json").write_text(json.dumps(rec, indent=1))
    print(f"T1196 arm {arm} not runnable: {why}", file=sys.stderr)
arms = [t.rsplit("-", 1)[1] for t in plan]
new = 0
for arm in arms:
    hang = o / f"{name(arm)}.hang.txt"
    text = hang.read_text(errors="replace") if hang.exists() else ""
    if sets[arm] and (o / f"{name(arm)}.started").exists() and not decided(arm) and (text.strip() or crash):
        why = "it did not return in the driver's time limit for one arm; the process was ended" if text.strip() else f"the process ended inside it: {crash.group(0)}"
        refuse(arm, why, traceback=text[-3000:], log_tail=log[-4000:])
        new += 1
for arm in arms:
    held = [a for a in sets if sets[a] and sets[a] < sets[arm] and refused(a)]
    if held and not decided(arm):
        refuse(arm, f"not run: it holds the setting of {held[0]}, which the device refused")
print(new, sum(not decided(a) for a in arms))
PY
)
if [ "${MOP%% *}" -gt 0 ] 2>/dev/null; then
  if [ "${MOP##* }" = 0 ]; then echo 0 > $O/done; echo "T1196 $LABEL: an arm ended the process and is recorded as refused; every arm is decided"; exit 0; fi
  echo "T1196 $LABEL: an arm ended the process and is recorded as refused; ${MOP##* } arm(s) left: resumable"; exit 7
fi
# pytest's own summary line only: the loader's log says "0 failed" on a clean load
SUM=$(grep -aE '^=+ .* in [0-9.]+s' run.last.log | tail -1)
if [ $prc = 0 ] && echo "$SUM" | grep -qE '(^|[^0-9])1 passed' && ! echo "$SUM" | grep -qE '[0-9]+ (failed|errors?|skipped)'; then
  if [ -e $O/done ]; then echo "T1196 $LABEL: ok"; exit 0; fi
  echo "T1196 $LABEL: the test passed but the plan is not all kept ($(cat $O/stopped 2>/dev/null)): resumable"; exit 7
fi
cut=0; grep -aqE 'Failed: Timeout \(>[0-9.]+s\) from pytest-timeout' run.last.log && echo "$SUM" | grep -qE '(^|[^0-9])1 failed' && ! echo "$SUM" | grep -qE '[0-9]+ errors?' && cut=1
if [ $cut = 1 ] || [ $prc = 124 ] || [ $prc = 130 ] || [ $prc = 143 ]; then
  echo "T1196 $LABEL: stopped by the clock or a signal (rc $prc, cut by pytest's timeout $cut): resumable"; exit 7
fi
echo "T1196_PYTEST_FAIL $LABEL rc=$prc first error: $(grep -anE 'Error|FAILED|Traceback|refus|T1196_INPUT' run.last.log | head -1 | cut -c1-300)"; exit 6
