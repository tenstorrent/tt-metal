#!/usr/bin/env bash
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
#
# indexer_fused on one Blackhole Galaxy's 4x4 layouts, one pytest process per layout (a process reads its mesh graph
# descriptor once; each process opens every 2D fabric its layout allows):
#   tray      a tray half, [LINE, RING]: FABRIC_2D, FABRIC_2D_TORUS_X (the 4x4 prefill stage)
#   subtorus  the 16-chip sub-torus, [RING, RING]: the three torus fabrics (needs its ring cables)
# The tray half -> chip map is per host: gen_pipeline_binding.py --layout 4x4 writes it once (Galaxy idle). A manual run,
# not in CI.
#
# Usage, from TT_METAL_HOME:
#   tests/ttnn/unit_tests/operations/experimental/indexer_fused/galaxy/run_galaxy_4x4.sh \
#       [--half top|bottom] [--layouts tray,subtorus] [-- <extra pytest args>]
set -uo pipefail

HALF=top
LAYOUTS=tray,subtorus
while [[ $# -gt 0 ]]; do
  case "$1" in
    --half) HALF="$2"; shift 2 ;;
    --layouts) LAYOUTS="$2"; shift 2 ;;
    --) shift; break ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done
case "$HALF" in top) RANK=0 ;; bottom) RANK=1 ;; *) echo "--half must be top or bottom" >&2; exit 2 ;; esac

HERE=tests/ttnn/unit_tests/operations/experimental/indexer_fused/galaxy
TOPO=models/demos/common/prefill/runners/topology_configuration
BINDING="$TOPO/pipeline_prefill_request_intragalaxy_2rank_4x4_sp1.$(hostname).yaml"
# The sub-torus: ASICs 3, 4, 7, 8 of trays 1-4 (single_bh_galaxy_subtorus_xy4_graph_descriptor.textproto).
SUBTORUS_CHIPS=${INDEXER_FUSED_SUBTORUS_CHIPS:-2,3,6,7,10,11,14,15,18,19,22,23,26,27,30,31}

rc=0
for layout in ${LAYOUTS//,/ }; do
  case "$layout" in
    tray)
      [[ -f "$BINDING" ]] || python3 models/demos/deepseek_v3_d_p/utils/gen_pipeline_binding.py --layout 4x4
      chips=$(sed -nE "s/.*\{rank: $RANK, .*TT_VISIBLE_DEVICES: \"([0-9,]+)\".*/\1/p" "$BINDING")
      [[ -n "$chips" ]] || { echo "no TT_VISIBLE_DEVICES for rank $RANK in $BINDING; regenerate it" >&2; exit 1; }
      desc=$TOPO/single_4x4_sp1_mgd.textproto ;;
    subtorus)
      chips=$SUBTORUS_CHIPS
      desc=models/demos/deepseek_v3_d_p/experimental_descriptors/single_bh_galaxy_subtorus_xy4_graph_descriptor.textproto ;;
    *) echo "unknown layout $layout" >&2; exit 2 ;;
  esac
  echo "===== indexer_fused 4x4 $layout: TT_VISIBLE_DEVICES=$chips"
  TT_VISIBLE_DEVICES=$chips TT_MESH_GRAPH_DESC_PATH=$PWD/$desc \
    python3 -m pytest "$HERE/test_indexer_fused_galaxy_4x4_bh.py" "$@" || rc=1
done
exit $rc
