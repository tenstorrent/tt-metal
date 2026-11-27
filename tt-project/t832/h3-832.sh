#!/bin/bash
# h3-832.sh: t832's exabox device job script for tt-project/exabox/submit.sh (runs on the node inside
# fh-job.sbatch; pass the driver with --with tt-project/t832/test_t832_drive.py). One H3 model, one clip length,
# one model load; the default and each low-res first steps arm run in repeated blocks (test_t832_drive.py).
# Settings (submit.sh --env K=V):
#   T832_MODEL   eros (10Eros-Max, the default) | base (standard MiniMax H3) | hyperflow | lightx2v
#   T832_FRAMES  243 = 10 s, 158 = 6 s
#   T832_ARM     dense | sol (H3_SOL_ATTN=1 at full resolution; the low-res stage is always dense)
#   T832_BLOCKS  "4:0,4:2@2/3+8:0,8:2@2/3" (groups of forwards:k[@scale]), T832_REPS (3), T832_SEEDS ("0"),
#   T832_WARM_FORWARDS (0), T832_FULL_WARM (1), T832_MAX_WARM (4)
# Results live in $F/t832/<model>_f<frames>_<arm> (kept across jobs, so a repeat resumes at the first group not
# finished) and are hard-linked into the run folder's out/ for `submit.sh fetch`.
# Exit 0: every group timed; 75: out of time with progress kept (new gens, new kernels or newly converted
# weights): submit.sh --repeat runs it again; anything else: failed.
set -o pipefail
. $FH_BIN/fh-h3-env.sh
W=$FH_TREE_DIR; fh_h3_env $W || { echo "[t832] tree or weights not ready"; exit 3; }
unset MINIMAX_H3_LOWRES_STEPS MINIMAX_H3_LOWRES_SCALE
export T832_MODEL=${T832_MODEL:-eros} T832_FRAMES=${T832_FRAMES:-243} T832_ARM=${T832_ARM:-sol}
export T832_BLOCKS=${T832_BLOCKS:-4:0,4:2@2/3} T832_REPS=${T832_REPS:-3} T832_SEEDS=${T832_SEEDS:-0}
case $T832_ARM in dense) ;; sol) export H3_SOL_ATTN=1;; *) echo "[t832] T832_ARM is dense or sol"; exit 3;; esac
case $T832_MODEL in
  eros) ;;
  base|hyperflow|lightx2v)
    # the other checkpoints: no 10Eros file, their own converted-weight folder; the text encoder, VAE and audio
    # models are the same files as 10Eros-Max's, so their converted copies are linked, not converted again
    unset H3_TRANSFORMER_FILE H3_TRANSFORMER_LAYOUT
    export TT_DIT_CACHE_DIR=$F/dit_cache/all T832_LORA=$F/models/lightx2v-h3-turbo
    mkdir -p $TT_DIT_CACHE_DIR/minimax-h3
    for e in $F/dit_cache/eros/minimax-h3/*; do
      case $(basename $e) in comfy_pruned*|transformer*) ;; *) [ -e $TT_DIT_CACHE_DIR/minimax-h3/$(basename $e) ] || ln -s $e $TT_DIT_CACHE_DIR/minimax-h3/;; esac
    done
    n=$(ls $MINIMAX_H3_MODEL_PATH/transformer/diffusion_pytorch_model-*-of-00014.safetensors.ok 2>/dev/null | wc -l)
    [ "$n" = 14 ] && [ -r $MINIMAX_H3_MODEL_PATH/transformer/diffusion_pytorch_model.safetensors.index.json ] ||
      { echo "[t832] the base transformer is not staged ($n of 14 checked shards in $MINIMAX_H3_MODEL_PATH/transformer): stage-base.sh"; exit 3; }
    if [ $T832_MODEL != base ]; then
      ls $T832_LORA/*.safetensors > /dev/null 2>&1 || { echo "[t832] no LoRA files in $T832_LORA"; exit 3; }
    fi;;
  *) echo "[t832] T832_MODEL is eros, base, hyperflow or lightx2v"; exit 3;;
esac
PH=${T832_MODEL}_f${T832_FRAMES}_$T832_ARM; STORE=$F/t832/$PH; mkdir -p $STORE $FH_OUT/out/$PH $FH_OUT/home
export T832_OUT=$STORE T832_DEADLINE=$((FH_DEADLINE - 75))
TMPDIR=/tmp/fh-$USER-${SLURM_JOB_ID:-$$}; mkdir -p $TMPDIR; export TMPDIR HOME=$FH_OUT/home
DRV=$W/models/tt_dit/tests/models/minimax_h3/test_fh${SLURM_JOB_ID:-$$}_drive.py
[ -r $FH_OUT/test_t832_drive.py ] || { echo "[t832] no test_t832_drive.py in the run folder (submit with --with)"; exit 3; }
cp $FH_OUT/test_t832_drive.py $DRV; trap 'rm -f $DRV; rm -rf $TMPDIR' EXIT
cd $FH_OUT || exit 3
LOG=h3-${SLURM_JOB_ID:-$$}.log; rm -f $STORE/done; : > $STORE/.t0
lines() { cat $STORE/results.jsonl 2>/dev/null | wc -l; }
n0=$(lines); left=$((FH_DEADLINE - $(date +%s)))
echo "[t832] $PH blocks=$T832_BLOCKS reps=$T832_REPS seeds=$T832_SEEDS host=$(hostname -s) commit=$(git -C $W rev-parse HEAD) aiclk=$(fh_aiclk) $(date -u '+%F %T') UTC, $left s, $n0 lines so far" | tee $LOG
env | grep -E '^(MINIMAX|TT_|HF_|H3_|LTX_|T832|PYTHONPATH)' | sort >> $LOG
# pytest's own timeout fires first so the device closes in the test's teardown; the hard stop is the backstop
timeout --foreground -k 10 $((left - 25)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
  --timeout=$((left - 60)) "$DRV" -k test_t832 2>&1 | tee -a $LOG; prc=${PIPESTATUS[0]}
n1=$(lines)
for f in $STORE/*; do [ -f "$f" ] && ln -f "$f" $FH_OUT/out/$PH/; done
echo "[t832] $PH pytest rc=$prc lines $n0 -> $n1 aiclk=$(fh_aiclk)" | tee -a $LOG
grep -E 't832 (out of time|done)' $LOG | sed 's/^.*| *//' | tail -3
if [ -e $STORE/done ] && [ "$prc" = 0 ]; then echo "T832_EXIT=0"; exit 0; fi
rc=${prc/#0/6}
if grep -qE 'WARNING .*t832 out of time' $LOG; then rc=75
elif [ "$(date +%s)" -ge $((FH_DEADLINE - 90)) ]; then
  if [ "$n1" -gt "$n0" ] || [ -n "$(timeout 8 find $TT_METAL_CACHE -newer $STORE/.t0 -type f -print -quit 2>/dev/null)" ] ||
     [ -n "$(timeout 8 find $TT_DIT_CACHE_DIR/minimax-h3 -maxdepth 3 -newer $STORE/.t0 -print -quit 2>/dev/null)" ]; then rc=75; fi
fi
echo "[t832] not done (pytest rc $prc)$([ $rc = 75 ] && echo ': out of time with progress kept, run it again')" | tee -a $LOG
echo "T832_EXIT=$rc"; exit $rc
