#!/usr/bin/env bash
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
#
# Submit on the exabox cluster (two cabled Galaxies of one quad; the quad partition takes whole quads only):
#   tt-sbatch run --root <this checkout> --cmd-file tests/ttnn/unit_tests/operations/experimental/all_to_all_matmul/galaxy/seam_4x4_job.sh \
#       -p bh_110a_quad9 -N 4 --topo-type quad-st --mode mpi-cluster -t 0-03:00:00 --timeout 170
# Results go to ${SEAM_OUT:-$TT_METAL_HOME/generated/seam_4x4_job.<stamp>} (set SEAM_OUT to a shared path to keep them).
#
# all_to_all_matmul on a 4x4 [RING,RING] stage split over two Galaxies (SC4 seam stage: host rank 0 rows 0-1, rank 1
# rows 2-3; TP on axis 0 crosses the hosts), this branch (the op + the MLA wiring that calls it).
# tt-sbatch --mode mpi-cluster -N 2: this script runs once, in the launcher container.
#   1  single-host baseline on this Galaxy's 4x4 sub-torus: op tests (placement change on one host), whole-layer A/B
#   2  seam: op tests (q-stem, converse, refusals; both axes; DRAM and L1 input) through tt-run, one rank per host
#   3  seam: whole MLA layer A/B (fused q-stem + converse vs the chain), Kimi K3.1 / GLM-5.3 full + GLM-5.3 shared
set -uo pipefail
cd "$TT_METAL_HOME"
STAMP=$(date +%m%d%H%M).$(hostname -s)
OUT=${SEAM_OUT:-$TT_METAL_HOME/generated/seam_4x4_job.$STAMP}; mkdir -p $OUT
HOSTS=$(awk 'NF && $1 !~ /^#/ {printf "%s,", $1}' "${TTRUN_DIR:-/etc/ttop}/hostfile" | sed 's/,$//')
echo "hosts=$HOSTS launcher=$(hostname -s)" | tee $OUT/hosts.txt
export TT_METAL_OPERATION_TIMEOUT_SECONDS=60 LOGURU_LEVEL=INFO
LAYER_ENV="MLA_A2AMM_IMPL=native MLA_A2AMM_QSTEM=1 EARLY_Q_CPU_CLOCK=0 EARLY_Q_AB_ROUNDS=2 TT_METAL_OPERATION_TIMEOUT_SECONDS=60"
OP_TEST=tests/ttnn/unit_tests/operations/experimental/all_to_all_matmul/galaxy/test_all_to_all_matmul_galaxy_4x4_bh.py
LAYER_TEST=models/demos/deepseek_v3_d_p/tests/sparse_mla/test_wkv_b2_fused_ab.py
SUBTORUS=2,3,6,7,10,11,14,15,18,19,22,23,26,27,30,31
RING_RING=models/demos/deepseek_v3_d_p/experimental_descriptors/single_bh_galaxy_subtorus_xy4_graph_descriptor.textproto
rc_all=0
note() { echo "$1 rc=$2" | tee -a $OUT/rc.txt; [[ $2 -eq 0 ]] || rc_all=1; }

# 1  one host (this Galaxy's sub-torus): the same tests without the seam
TT_VISIBLE_DEVICES=$SUBTORUS TT_MESH_GRAPH_DESC_PATH=$PWD/$RING_RING TT_METAL_CACHE=$TT_METAL_HOME/generated/cache.single_op \
  timeout 1800 python3 -m pytest $OP_TEST -v --timeout=900 >$OUT/1_single_op.log 2>&1
note 1_single_op $?
grep -E "A2AMM-PERF|PASSED|FAILED|ERROR|passed|failed" $OUT/1_single_op.log | tail -45
env $LAYER_ENV TT_VISIBLE_DEVICES=$SUBTORUS TT_MESH_GRAPH_DESC_PATH=$PWD/$RING_RING \
  TT_METAL_CACHE=$TT_METAL_HOME/generated/cache.single_layer \
  timeout 3600 python3 -m pytest -s --timeout=0 $LAYER_TEST -k layer_both_sites_ab >$OUT/1_single_layer.log 2>&1
note 1_single_layer $?
grep -E "BOTH_SITES|passed|failed|skipped|error" $OUT/1_single_layer.log | tail -25

# 2  seam: op tests
SEAM_LOGS=$OUT/2_seam_op SEAM_ENV="TT_METAL_OPERATION_TIMEOUT_SECONDS=60" timeout 2700 \
  bash tests/ttnn/unit_tests/operations/experimental/all_to_all_matmul/galaxy/run_seam_4x4.sh --hosts "$HOSTS" -- \
  $OP_TEST -v --timeout=900 >$OUT/2_seam_op.log 2>&1
note 2_seam_op $?
cat $OUT/2_seam_op.log | tail -40
grep -rhE "A2AMM-PERF|PASSED|FAILED|passed|failed" $OUT/2_seam_op 2>/dev/null | tail -80

# 3  seam: whole MLA layer A/B
SEAM_LOGS=$OUT/3_seam_layer SEAM_ENV="$LAYER_ENV" timeout 5400 \
  bash tests/ttnn/unit_tests/operations/experimental/all_to_all_matmul/galaxy/run_seam_4x4.sh --hosts "$HOSTS" -- \
  -s --timeout=0 $LAYER_TEST -k layer_both_sites_ab >$OUT/3_seam_layer.log 2>&1
note 3_seam_layer $?
cat $OUT/3_seam_layer.log | tail -40
grep -rhE "BOTH_SITES|PASSED|FAILED|passed|failed" $OUT/3_seam_layer 2>/dev/null | tail -60

cp generated/early_q_fused_ab/results.jsonl $OUT/results.jsonl 2>/dev/null
cat $OUT/rc.txt
exit $rc_all
