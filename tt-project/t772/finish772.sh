#!/bin/bash
# t772 finish step, model-free: the waiting hand-off's on_pass_cmd, run from the project root once wait772.sh passes.
# Safe to run twice. It starts no VBench scoring and no device job:
#   1. rebuilds the VBench summary of LightX2V d2 (and the partial hf) against dense from the per-clip logs;
#   2. if chain c6 made 10 s d2 rows, reads them with eval772.py (PSNR and audio against dense, one process, nice 19);
#   3. finish772.py final: appends both to RESULTS.md once and writes the final hand-off to $TTP_RESULT;
#   4. commits this task's changed files in tt-project/t772 with tp-commit.
set -u
P=/home/smarton/fasth3/tt-metal; T=$P/tt-project/t772; D=/home/smarton/fasth3/data/t772; R7=/home/smarton/fasth3/data/t707
OUT=${TTP_RESULT:?finish772.sh: TTP_RESULT is not set}
cd $P || exit 1
mkdir -p $D/tmp
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 TMPDIR=$D/tmp
arms=(lightx2v_f158.d2); ls $D/vb/lightx2v_f158.hf_*.log > /dev/null 2>&1 && arms+=(lightx2v_f158.hf)
nice -n 19 $R7/vbench_env/bin/python $P/tt-project/t769/vbsum769.py $D/vb lightx2v_f158.dense "${arms[@]}" > $D/tmp/vbsum772.out 2>&1
echo "[finish772] vbsum769 exit $? (1 = some clip pairs missing; the ex2 pairs always are)"
if [ -s $T/c6.results ] && ls $D/out/lightx2v_f243/d2/*.mp4 > /dev/null 2>&1; then
  timeout 420 nice -n 19 $P/python_env/bin/python3 $T/eval772.py --stills --only lightx2v_f243 > $D/eval_f243.md 2>&1
  echo "[finish772] eval772 --only lightx2v_f243 exit $? (table: $D/eval_f243.md)"
else
  echo "[finish772] no 10 s d2 clips: eval772 not run"
fi
$P/python_env/bin/python3 $T/finish772.py final "$OUT" || { echo "[finish772] finish772.py failed"; exit 1; }
[ "${FINISH772_DRY:-0}" = 1 ] && { echo "[finish772] dry run: no commit"; exit 0; }
ch=()
for f in RESULTS.md c6.results; do  # not c6.log or c6.state: a relaunched chain rewrites them
  [ -e $T/$f ] || continue
  if ! git -C $P ls-files --error-unmatch tt-project/t772/$f > /dev/null 2>&1 || ! git -C $P diff --quiet -- tt-project/t772/$f; then ch+=(tt-project/t772/$f); fi
done
if [ ${#ch[@]} -gt 0 ]; then
  $P/tt-project/harness/bin/tp-commit "tt-project: t772 finish step: LightX2V d2 VBench and 10 s rows, chain c6 files

Co-Authored-By: Claude <noreply@anthropic.com>" "${ch[@]}" || echo "[finish772] tp-commit failed: ${ch[*]}"
fi
grep -q '"status": "done"' "$OUT" && echo "[finish772] hand-off written to $OUT"
