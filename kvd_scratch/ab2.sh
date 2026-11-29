#!/bin/bash
# usage: ab.sh <mesh: 8x4|carve|stage> <tag> <set: narrow|rest|all>: main (main-base) then new (kvd-pr), one pytest
# session each, CI env; real-data full + shared on one cache fill (SCRATCH_REAL_BOTH). Rows into ${RAW:-ab_raw.csv} / ab.csv.
S=/data/pjosipovic/.claude-tmp/claude-4237/-home-pjosipovic-tt-metal/0e40185b-c4b7-4c69-ae99-34ac72f9da1a/scratchpad
mesh=$1; tag=$2; set=$3
P=models/demos/deepseek_v3_d_p/tests/sparse_mla/test_sparse_mla_perf.py
case $mesh in 8x4) B=galaxy-8x4;; carve) B=galaxy-4x4-subtorus;; stage) B=galaxy-4x4;; esac
ids=()
real() { for n in $LENS; do for L in L42-max L58-median; do ids+=("$P::test_sparse_mla_real_data_perf[blackhole-$B-glm_5_3-no_indexer-$L-$n]"); done; done; }
if [[ $set == narrow ]]; then LENS="512k"; real
else
  if [[ $set == all ]]; then LENS="512k 256k 128k 64k"; else LENS="256k 128k 64k"; fi
  real
  for sc in warm long; do for c in glm_5_3 glm_5_3-no_indexer; do ids+=("$P::test_sparse_mla_perf[blackhole-$sc-$B-$c]"); done; done
fi
for arm in main new; do
  W=${NEW_W:-/home/pjosipovic/tt-metal-worktrees/kvd-pr}; [[ $arm == main ]] && W=/home/pjosipovic/tt-metal-worktrees/main-base
  log=ab_${tag}_${arm}.log
  t0=$(date +%s)
  env W=$W TT_METAL_SHM_TRACKING_DISABLED=1 LOGURU_LEVEL=ERROR SCRATCH_REAL_BOTH=1 SPARSE_MLA_REAL_DATA_4X4=1 \
    timeout 5400 $S/kvd_run_mesh.sh $mesh $log "${ids[@]}" -s --tb=line > /dev/null 2>&1
  python3 $S/ab_parse.py $S/$log $mesh $arm >> $S/${RAW:-ab_raw.csv}
  echo "== $tag $arm: $(grep -c ' traced: ' $S/$log) traced lines in $(( $(date +%s) - t0 )) s; $(grep SAFE_PYTEST_RESULT $S/$log)"
done
python3 $S/ab_table.py $S/${RAW:-ab_raw.csv} $S/${OUT:-ab.csv}
