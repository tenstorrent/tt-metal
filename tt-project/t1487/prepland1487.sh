#!/bin/bash
# prepland1487.sh: stages the device on/off jobs of task 1487's head (after prep1487.sh; CPU only, run it through
# harness/bin/fasth3-cpu). Run it again at will: every file is built anew from its source and only replaced when
# it differs.
#  - the tree of the commit in LAND.sha beside this script (the head: origin/ltx-rt 9ef37adb150f + the chroma trim),
#    by git archive as prep1487.sh makes the base tree; job/LAND.sha. run1487.sh's label v1tl renders on it, v1th on
#    the base (job/HEAD.sha).
#  - job/drive_t1487.py: task 1482's driver as prep1487.sh stages it, plus
#      arm 2o = arm 2p with MINIMAX_H3_CHROMA_RAMP_TRIM=0 in the clip's request env (ARMS, TWO, the 5 s list;
#      TRIM_OF), the key in REQUEST_KEYS (popped before and after every clip, so no other arm ever has it set);
#      the log line "chroma ramp trim" kept and written to the record as chroma_log (the tree logs one only for a
#      clip it leaves as decoded);
#      the colour-line check of arm 2e under label v1tl only on a tree that has MINIMAX_H3_REFINE_COLOR (task 1482's
#      landing commit; this task's trees do not, so the fast recipe keeps no colour by default and no line is due).
#  - job/run1487.sh: as prep1487.sh stages it, with MINIMAX_H3_CHROMA_RAMP_TRIM unset at load.
#  - the HyperFlow jobs: hf/{jit,dit_cache} as reflink copies of task 1482's (/home/smarton/fasth3/data/t1482/hf),
#    job/runhf1487.sh (beside this script) and job/drive_t1429.py (task 1429's driver, unchanged).
set -euo pipefail
D=$(cd "$(dirname "$0")" && pwd); G=/home/smarton/fasth3/tt-metal
R=/home/smarton/fasth3/data/t1487; DRV=4091f610860cd876f300f1b131090fed9cc997ec; S=/home/smarton/fasth3/data/t1482/hf
SHA=$(head -c 40 "$D/LAND.sha"); T=$R/tree-${SHA:0:12}
[ -s $R/job/HEAD.sha ] && [ -d $R/dit_cache ] || { echo "PREPLAND1487 run prep1487.sh first"; exit 3; }
mkdir -p $R/tmp $R/out $R/job $R/hf/tmp $R/hf/out
if [ ! -e $T/COMMIT ]; then
  rm -rf $T.new; mkdir -p $T.new
  git -C $G archive $SHA models tests tt_py_test_utils_common conftest.py pytest.ini | tar -x -C $T.new
  echo $SHA > $T.new/COMMIT; mv $T.new $T
fi
[ "$(cat $T/COMMIT)" = "$SHA" ] || { echo "PREPLAND1487 $T is not a tree of $SHA"; exit 3; }
grep -q '^CHROMA_RAMP_TRIM_ENV = "MINIMAX_H3_CHROMA_RAMP_TRIM"' $T/models/tt_dit/pipelines/minimax_h3/policy.py ||
  { echo "PREPLAND1487 the tree at $T has no chroma trim switch"; exit 3; }
grep -q '^FIRST_LATENT_HOLD_ENV = ' $T/models/tt_dit/pipelines/minimax_h3/policy.py ||
  { echo "PREPLAND1487 the tree at $T has no first-latent hold switch"; exit 3; }
put() {  # <new file> <staged file>: replace only a file that differs
  if cmp -s "$1" "$2"; then rm -f "$1"; else mv "$1" "$2"; echo "PREPLAND1487 wrote $2"; fi
}
cp $D/LAND.sha $R/job/LAND.sha.new; put $R/job/LAND.sha.new $R/job/LAND.sha
git -C $G show $DRV:tt-project/t1482/drive_t1482.py | sed -e 's/1482/1487/g' -e 's/(ex4|ex1|ex2)(s|fl)/(ex4|fa|mo)(s|fl)/' > $R/tmp/drive_t1487.orig.py
python3 -I - $R/tmp/drive_t1487.orig.py $R/job/drive_t1487.py.new <<'PY'
import sys

src = open(sys.argv[1]).read()
K = "MINIMAX_H3_CHROMA_RAMP_TRIM"
edits = [  # (old, new): each old text is in the driver exactly once
    ('    "2p": "lcm",\n', '    "2p": "lcm",\n    "2o": "lcm",  # t1487: arm 2p with %s=0 (TRIM_OF)\n' % K),
    ('TWO = (\n    "2i",\n    "2p",\n', 'TWO = (\n    "2i",\n    "2p",\n    "2o",\n'),
    ('arm in ("2x", "2p", "2i")', 'arm in ("2x", "2p", "2o", "2i")'),
    ('    "MINIMAX_H3_PROMPT_KEYFRAMES",\n)\n', '    "MINIMAX_H3_PROMPT_KEYFRAMES",\n    "%s",\n)\n' % K),
    ('STEPS_OF = {"2t": 12}', 'TRIM_OF = {"2o": "0"}  # %s: the head\'s chroma trim off (unset: the tree decides)\n'
     'STEPS_OF = {"2t": 12}' % K),
    ('            env["MINIMAX_H3_REFINE_COLOR"] = COLOR_OF[c["arm"]]\n',
     '            env["MINIMAX_H3_REFINE_COLOR"] = COLOR_OF[c["arm"]]\n'
     '        if c["arm"] in TRIM_OF:\n            env["%s"] = TRIM_OF[c["arm"]]\n' % K),
    ('"one pass")  # fmt: skip', '"one pass", "chroma ramp trim")  # fmt: skip'),
    ('            "sampler_log": [x for x in lines if "sampler" in x][:4],\n',
     '            "sampler_log": [x for x in lines if "sampler" in x][:4],\n'
     '            "chroma_log": [x for x in lines if "chroma ramp trim" in x][:4],\n'),
    ('asked is None and LABEL == "v1tl"', 'asked is None and LABEL == "v1tl" and hasattr(policy, "REFINE_COLOR_ENV")'),
]
for old, new in edits:
    assert src.count(old) == 1, f"{src.count(old)} of {old!r}"
    src = src.replace(old, new)
assert src.startswith("# READY1487\n")
compile(src, "drive_t1487.py", "exec")
open(sys.argv[2], "w").write(src)
PY
put $R/job/drive_t1487.py.new $R/job/drive_t1487.py
git -C $G show $DRV:tt-project/t1482/run1482.sh | sed -e 's/1482/1487/g' \
  -e 's/MINIMAX_H3_REFINE_COLOR CI SLURM_JOB_ID/MINIMAX_H3_REFINE_COLOR MINIMAX_H3_CHROMA_RAMP_TRIM CI SLURM_JOB_ID/' > $R/job/run1487.sh.new
grep -q 'MINIMAX_H3_CHROMA_RAMP_TRIM CI SLURM_JOB_ID' $R/job/run1487.sh.new || { echo "PREPLAND1487 run1487.sh's unset list did not change"; exit 3; }
put $R/job/run1487.sh.new $R/job/run1487.sh
for d in jit dit_cache; do
  if [ ! -e $R/hf/$d ]; then rm -rf $R/hf/$d.part; cp -a --reflink=auto $S/$d $R/hf/$d.part; mv $R/hf/$d.part $R/hf/$d; fi
done
find $R/hf/dit_cache -name '*.lock' -delete
[ -z "$(find $R/hf/dit_cache $R/hf/jit -xtype l -print -quit)" ] || { echo "PREPLAND1487 broken link under hf/dit_cache or hf/jit"; exit 3; }
cp $D/runhf1487.sh $R/job/runhf1487.sh.new; put $R/job/runhf1487.sh.new $R/job/runhf1487.sh
cp $G/tt-project/t1429/drive_t1429.py $R/job/drive_t1429.py.new; put $R/job/drive_t1429.py.new $R/job/drive_t1429.py
echo "PREPLAND1487 ok: tree $(cat $T/COMMIT); job $(ls $R/job | tr '\n' ' '); hf $(ls $R/hf | tr '\n' ' ')"
