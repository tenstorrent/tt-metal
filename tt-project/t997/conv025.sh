#!/bin/bash
# t997: the one conversion of the Mystic Full 0.25 file (v1nm025.safetensors) on blx04 (coordinator updates 00:10 and
# 00:31 PST 11-29), done the way task 1007's qconv job converted v1tm025: one preemptable broker job with a 900 s
# limit (never more: user msg 945) loads the transformer on the 4x8 mesh, so the tree writes its converted weights
# into FastH3's shared folder, one copy for every task:
#   /home/smarton/fasth3/data/shared/v1nm025/comfy_pruned_v1nm025_<bytes>_resident_adaln/TP4_0_SP8_1_mesh4x8_bf16
# under flock on /home/smarton/fasth3/data/shared/v1nm025.lock, CONVERTED.ok written last. No clip is rendered.
#   conv025.sh <commit>
# Code: the tree snapshot of <commit> under /home/smarton/fasth3/data/t940 (t940's setup940.sh) on #889's build, the
# environment of the Full row's own jobs (t940/run940.sh). The file is read in place where where025.sh finds it; its
# sha256 was checked once on the CPU (chainconv025.sh, through fasth3-cpu): the job checks the size and that the
# file is the one that was hashed. A preempted job leaves only a staging folder; the next job removes it and starts
# the write again. Disk is checked before the submit (device-lint, fasth3-blx04-disk), not here (#804).
# Exit 0: converted (or already there, or sulphur's own converted weights exist: nothing written). 3: set-up.
# 7: the lock is held. 8: the load passed but the folder is short. Else pytest's exit (6: passed without its marker).
set -o pipefail
SHA=${1:?commit}; STEM=v1nm025; SIZE=40222982264
SUM=7215ea7012f317e646888da6ef4422fb51161505b03a5987120c60cc097811fc
P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t940; D=$P/t997
B=$P/worktrees/t889; BUILD=$(cat $P/t889/COMMIT.build)
T0=$(date +%s); END=$((T0 + 860))
die() { echo "[t997-conv] $*"; echo "T997_CONV_EXIT=3"; exit 3; }
want=$(git -C $B rev-parse "$SHA^{commit}") || die "no commit $SHA"
W=$R/tree-${want:0:12}
[ "$(cat $W/COMMIT 2>/dev/null)" = "$want" ] || die "no tree snapshot of $want at $W"
git -C $B diff --quiet $want -- ttnn tt_metal || die "ttnn or tt_metal in $B differ from $want"
# the op's device kernels are compiled from $B when the job runs: the host build needs only the rest to be equal
git -C $B diff --quiet $BUILD $want -- ttnn tt_metal ':!ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels' \
  || die "the build ($BUILD) differs from $want in host code"
F=$(bash $D/where025.sh $STEM) || die "no whole $STEM.safetensors on this box (where025.sh)"
[ "$(stat -Lc %s $F)" = $SIZE ] || die "$F has $(stat -Lc %s $F) bytes, not $SIZE"
FX=/home/smarton/fasth3/data/t979/k/post/$STEM.sha256  # <sha256> <device:inode:mtime of the file hashed> ...
[ "$(awk '{print $1, $2; exit}' $FX 2>/dev/null)" = "$SUM $(stat -Lc %d:%i:%Y $F)" ] \
  || die "$F is not the file whose sha256 was checked ($FX)"
N=comfy_pruned_${STEM}_${SIZE}_resident_adaln; L=TP4_0_SP8_1_mesh4x8_bf16
E=$R/dit_cache/minimax-h3; SH=/home/smarton/fasth3/data/shared/$STEM; LEAF=$SH/$N/$L
X=$(ls -d /home/sulphur/tt_dit_cache/*/minimax-h3/$N/$L 2>/dev/null | head -1)
if [ -n "$X" ] && [ -s $X/cache_dict.json ]; then
  echo "[t997-conv] sulphur's own converted weights exist at $X: nothing to convert"; echo "T997_CONV_EXIT=0"; exit 0
fi
[ -d $SH/$N ] && [ "$(readlink -f $E/$N)" = "$(readlink -f $SH/$N)" ] \
  || die "$E/$N is not a link to $SH/$N: the job would write a second copy"
exec 9>> $SH.lock
flock -w 20 9 || { echo "[t997-conv] $SH.lock is held: another job converts $STEM"; echo "T997_CONV_EXIT=7"; exit 7; }
if [ -e $SH/CONVERTED.ok ] && [ -s $LEAF/cache_dict.json ]; then
  echo "[t997-conv] converted already: $(head -2 $SH/CONVERTED.ok | tr '\n' ' ')"; echo "T997_CONV_EXIT=0"; exit 0
fi
rm -rf $SH/$N/.$L.staging-*  # what a preempted job of ours left (the lock is ours: nobody writes there now)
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
export H3_TRANSFORMER_FILE=$F H3_TRANSFORMER_LAYOUT=comfy_pruned
NEED="$B/ttnn/ttnn/_ttnn.so $B/build_Release/lib/_ttnncpp.so $MINIMAX_H3_MODEL_PATH/transformer $TT_METAL_CACHE"
NEED="$NEED $E/text_encoder $E/vae_decoder_t7_h16_w16_pxdenorm $E/vision_tower $D/drive_conv025.py"
for f in $NEED; do [ -r $f ] || die "missing $f"; done
O=/home/smarton/fasth3/data/t979/conv025; OUT=$O/batch; mkdir -p $OUT/home $R/tmp; cd $OUT || die "no $OUT"
export HOME=$OUT/home T997_CONV_OUT=$O; JOB=${TT_DEVICE_MCP_JOB_TAG%%-*}
python -c "import ttnn, models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3 as m
assert ttnn.__file__.startswith('$B/') and m.__file__.startswith('$W/'), (ttnn.__file__, m.__file__)" \
  || die "ttnn is not the built tree's or the model code is not the snapshot's"
# not named test_*.py: pytest runs a file named on its command line, and no other run of that folder collects it
DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_conv025.py
cp $D/drive_conv025.py $DRV; trap 'rm -f $DRV' EXIT
rm -f $O/done_conv; left=$((END - $(date +%s)))
echo "[t997-conv] job=$JOB host=$(hostname) code=$want build=$B@$BUILD file=$F $(TZ=America/Los_Angeles date '+%F %T %Z')" | tee -a run.log
env | grep -E '^(MINIMAX|TT_|HF_|H3_|LTX_|T997|PYTHONPATH)' | sort >> run.log
timeout --foreground -k 10 $((left - 5)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
  --timeout=$((left - 15)) "$DRV" -k test_conv025 2>&1 | tee run.last.log; prc=${PIPESTATUS[0]}
cat run.last.log >> run.log
ok=0; [ "$prc" = 0 ] && grep -qE "^=+ 1 passed" run.last.log && ! grep -qE "^=+ .*(failed|error|skipped)" run.last.log \
  && [ -e $O/done_conv ] && ok=1
echo "[t997-conv] rc=$prc passed=$ok took $(($(date +%s) - T0)) s" | tee -a run.log
if [ $ok != 1 ]; then
  echo "T997_CONV_PYTEST_FAIL rc=$prc: $(grep -m1 -E 'Error|FAILED|Timeout|Traceback' run.last.log | cut -c1-200)" | tee -a run.log
  echo "T997_CONV_EXIT=${prc/#0/6}"; exit ${prc/#0/6}
fi
n=$(ls $LEAF 2>/dev/null | wc -l)
{ [ -s $LEAF/cache_dict.json ] && [ "$n" -ge 500 ]; } \
  || { echo "[t997-conv] no whole converted folder at $LEAF ($n files)" | tee -a run.log; echo "T997_CONV_EXIT=8"; exit 8; }
printf 'source sha256 %s  %s  %s bytes\nfiles %s  size %s  folder %s\nwritten %s by FastH3 task 997, blx04 job %s, code %s\nuse: link <TT_DIT_CACHE_DIR>/minimax-h3/%s to %s (one copy: never copy it)\n' \
  $SUM $F $SIZE $n "$(timeout 60 du -sh $LEAF | cut -f1)" $LEAF "$(TZ=America/Los_Angeles date '+%F %H:%M %Z')" "$JOB" \
  ${want:0:12} $N $SH/$N > $SH/CONVERTED.ok.new
mv $SH/CONVERTED.ok.new $SH/CONVERTED.ok; echo "[t997-conv] $(head -2 $SH/CONVERTED.ok | tr '\n' ' ')" | tee -a run.log
echo "T997_CONV_EXIT=0"
