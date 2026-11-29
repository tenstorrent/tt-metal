#!/bin/bash
# t1003 blx04 broker job (from t916/run916.sh): one model load, LightX2V (base H3 + the LightX2V 4-step LoRA, video
# shift 6) on the task's landing head, one clip length, the default path first (nothing set: image jobs must run the
# ring attention matmuls at LoFi, text jobs at HiFi2, and a change of job kind must compile nothing after the first
# clip of a kind), then the comparison arms drive_t1003.py sets per request. A rerun resumes after the timed clips kept.
#   run1003.sh <commit> <tag>     tag ten*: 10 s (243 frames); tag six*: 6 s (158 frames, with the warm requests)
# Python comes from the snapshot prep1003.sh made of <commit>; the binaries from #941's built worktree, whose ttnn
# and tt_metal equal that commit: no new build. Kernel cache: the task's own, data/t1003/jit (prep1003.sh seeds it
# from #916's). Converted weights: links to #772's. Output: /home/smarton/fasth3/data/t1003/out/<tag>/ (records,
# clips/). Ends itself before 600 s (T1003_BUDGET 570). Disk is checked by device-lint before the submit, not
# here (#804).
# Exit 0: pytest passed (clips may be left: the done marker says whether all ran); else failed.
set -o pipefail
SHA=${1:?commit}; TAG=${2:?tag}
P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t1003; D=$P/t1003
W=$R/tree-${SHA:0:12}; B=$P/worktrees/t941
T0=$(date +%s); END=$((T0 + ${T1003_BUDGET:-570}))
SF_ARMS="sf.hifi.0.w,sf.hifi.0.t,sf.hifi.1.t,sf.dense.0.w,sf.dense.0.t,sf.dense.1.t"
FL_ARMS="fl2v.hifi.0.w,fl2v.hifi.0.t,fl2v.hifi.1.t,fl2v.dense.0.w,fl2v.dense.0.t,fl2v.dense.1.t"
case $TAG in
  # step 4's order (text, first-and-last-frame, text, start-frame, text, first-and-last-frame), more timed clips,
  # the start-frame comparison arms (#916 has the first-and-last-frame ones), then step 7's text clips as far as
  # the time goes
  # the rebased landing head: step 4's order alone (job 257 on the head before the rebase made the comparison clips)
  tenr*) FR=243; PLAN="t2v.def.0.w,fl2v.def.0.w,t2v.def.0.t,sf.def.0.w,t2v.def.1.t,fl2v.def.0.t,sf.def.0.t,fl2v.def.1.t,sf.def.1.t";;
  ten*) FR=243; PLAN="t2v.def.0.w,fl2v.def.0.w,t2v.def.0.t,sf.def.0.w,t2v.def.1.t,fl2v.def.0.t,sf.def.0.t,fl2v.def.1.t,sf.def.1.t,t2v.def.2.t,t2v.def.3.t,t2v.def.4.t,$SF_ARMS,t2v.lofi.2.w,t2v.lofi.2.t,t2v.lofi.3.t,t2v.lofi.4.t,t2v.lofi.0.t,t2v.lofi.1.t,t2v.dense.2.w,t2v.dense.2.t,t2v.dense.3.t,t2v.dense.4.t,t2v.dense.0.t,t2v.dense.1.t,$FL_ARMS";;
  # the same order behind the pipeline's own warm requests: the first image job of each kind should compile nothing
  # the text default's landing head (10 s text jobs at LoFi with nothing set): the server's warm requests first, so
  # the first text job should compile nothing; then changes of kind, more text clips and the off switch
  text*) FR=243; PLAN="warmreq,t2v.def.0.w,t2v.def.0.t,fl2v.def.0.w,t2v.def.1.t,sf.def.0.w,t2v.def.2.t,fl2v.def.0.t,sf.def.0.t,t2v.def.3.t,t2v.def.4.t,t2v.hifi.0.w,t2v.hifi.0.t,t2v.hifi.1.t";;
  six*) FR=158; PLAN="t2v.def.0.w,warmreq,fl2v.def.0.w,t2v.def.0.t,sf.def.0.w,t2v.def.1.t,fl2v.def.0.t,sf.def.0.t,fl2v.def.1.t,sf.def.1.t,$SF_ARMS,$FL_ARMS";;
  *) echo "[t1003] unknown tag $TAG"; exit 3;;
esac
want=$(cat $W/COMMIT 2>/dev/null)
[ -n "$want" ] && [ "${want:0:${#SHA}}" = "$SHA" ] || { echo "[t1003] no tree snapshot of $SHA at $W: run prep1003.sh"; exit 3; }
git -C $B diff --quiet $want -- ttnn tt_metal || { echo "[t1003] ttnn or tt_metal in $B differ from $want"; exit 3; }
git -C $B diff --quiet "$(cat $P/t941/COMMIT.t941)" -- ttnn tt_metal || { echo "[t1003] $B is not built at its sources"; exit 3; }
source /home/smarton/fasth3/tt-metal/python_env/bin/activate
export LD_LIBRARY_PATH=$B/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TT_METAL_HOME=$B PYTHONPATH=$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp HF_HUB_OFFLINE=1
export TT_METAL_CACHE=$R/jit
unset H3_TRANSFORMER_FILE H3_TRANSFORMER_LAYOUT MINIMAX_H3_SDPA_MM_FIDELITY MINIMAX_H3_RECAPTURE_KEEPS_AUDIO \
  MINIMAX_H3_DIT_FSDP MINIMAX_H3_TOPOLOGY MINIMAX_H3_ADALN_PRECOMPUTE MINIMAX_H3_ADALN_PRECOMPUTE_ROWS \
  MINIMAX_H3_LOWRES_STEPS MINIMAX_H3_LORA_PATH MINIMAX_H3_LORA_STRENGTH MINIMAX_H3_VIDEO_SHIFT MINIMAX_H3_AUDIO_SHIFT
for v in $(env | sed -n 's/^\(H3_SOL_[A-Z0-9_]*\)=.*/\1/p'); do unset $v; done
export MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1
export TT_DIT_CACHE_DIR=$R/dit_cache MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1
E=$R/dit_cache/minimax-h3
export T1003_LORA=/home/smarton/models/lightx2v-h3-turbo/minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors
NEED="$T1003_LORA $B/ttnn/ttnn/_ttnn.so $B/build_Release/lib/_ttnncpp.so $MINIMAX_H3_MODEL_PATH/transformer"
NEED="$NEED $E/transformer_resident_adaln_minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16_97b775707bb5_x1.0/TP4_0_SP8_1_mesh4x8_bf16/cache_dict.json"
NEED="$NEED $E/text_encoder $E/vae_decoder_t7_h16_w16_pxdenorm $E/vision_tower $R/keys/key_first.png $R/keys/key_last.png"
NEED="$NEED $D/drive_t1003.py $D/fasth3_ab.py"
for f in $NEED; do [ -r $f ] || { echo "[t1003] missing $f"; exit 3; }; done
O=$R/out/$TAG
gens() { [ -f $O/results.jsonl ] && wc -l < $O/results.jsonl || echo 0; }
[ ! -e $O/done ] || { echo "[t1003] done already"; echo "T1003_EXIT=0"; exit 0; }
OUT=$O/batch; mkdir -p $OUT/home $R/tmp; cd $OUT || exit 3
export HOME=$OUT/home T1003_ROOT=$O T1003_KEYS=$R/keys T1003_FRAMES=$FR T1003_PLAN=$PLAN
export T1003_DIR=$D T1003_DEADLINE=$((END - 40)) T1003_JOB=${TT_DEVICE_MCP_JOB_TAG%%-*}
# not named test_*.py: pytest runs a file named on its command line, and no other run of that folder collects it.
DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t1003_$TAG.py
cp $D/drive_t1003.py $DRV; trap 'rm -f $DRV' EXIT
g0=$(gens); left=$((END - $(date +%s)))
echo "[t1003] tag=$TAG frames=$FR job=$T1003_JOB host=$(hostname) code=$want build=$B $(TZ=America/Los_Angeles date '+%F %T') PST" | tee -a run.log
env | grep -E '^(MINIMAX|TT_|HF_|H3_|LTX_|T1003|PYTHONPATH)' | sort >> run.log
timeout --foreground -k 10 $((left - 5)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
  --timeout=$((left - 15)) "$DRV" -k test_t1003 2>&1 | tee run.last.log; prc=${PIPESTATUS[0]}
cat run.last.log >> run.log
ok=0; [ "$prc" = 0 ] && grep -qE "^=+ 1 passed" run.last.log && ! grep -qE "^=+ .*(failed|error|skipped)" run.last.log && ok=1
g1=$(gens)
echo "[t1003] rc=$prc passed=$ok gens $g0 -> $g1 done=$([ -e $O/done ] && echo yes || echo no)" | tee -a run.log
# a passed pytest with clips left is a clean end (out of time)
if [ $ok = 1 ]; then echo "T1003_EXIT=0"; exit 0; fi
echo "T1003_PYTEST_FAIL rc=$prc: $(grep -m1 -E 'Error|FAILED|Timeout|Traceback' run.last.log | cut -c1-200)" | tee -a run.log
echo "T1003_EXIT=${prc/#0/6}"; exit ${prc/#0/6}
