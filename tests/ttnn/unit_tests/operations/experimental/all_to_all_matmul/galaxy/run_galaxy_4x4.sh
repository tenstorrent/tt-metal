#!/usr/bin/env bash
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
#
# all_to_all_matmul on one Blackhole Galaxy's 4x4 layouts, one pytest process per layout (a process reads its mesh
# graph descriptor once):
#   line_ring  a tray half, [LINE, RING] (FABRIC_2D_TORUS_X): the production 4x4 prefill stage
#   line_line  a tray half, [LINE, LINE] (FABRIC_2D)
#   ring_ring  the 16-chip sub-torus, [RING, RING] (FABRIC_2D_TORUS_XY; needs its ring cables)
#   ring_line  the sub-torus chips, [RING, LINE] (FABRIC_2D_TORUS_Y: axis 0 a ring, axis 1 a line)
# The tray half -> chip map is per host: gen_pipeline_binding.py --layout 4x4 writes it once (Galaxy idle).
#
# Usage, from TT_METAL_HOME:
#   tests/ttnn/unit_tests/operations/experimental/all_to_all_matmul/galaxy/run_galaxy_4x4.sh \
#       [--half top|bottom] [--layouts line_ring,line_line,ring_ring,ring_line] [-- <extra pytest args>]
set -uo pipefail

HALF=top
LAYOUTS=line_ring,line_line,ring_ring,ring_line
while [[ $# -gt 0 ]]; do
  case "$1" in
    --half) HALF="$2"; shift 2 ;;
    --layouts) LAYOUTS="$2"; shift 2 ;;
    --) shift; break ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done
case "$HALF" in top) RANK=0 ;; bottom) RANK=1 ;; *) echo "--half must be top or bottom" >&2; exit 2 ;; esac

HERE=tests/ttnn/unit_tests/operations/experimental/all_to_all_matmul/galaxy
TOPO=models/demos/common/prefill/runners/topology_configuration
BINDING="$TOPO/pipeline_prefill_request_intragalaxy_2rank_4x4_sp1.$(hostname).yaml"
[[ -f "$BINDING" ]] || python3 models/demos/deepseek_v3_d_p/utils/gen_pipeline_binding.py --layout 4x4
HALF_CHIPS=$(sed -nE "s/.*\{rank: $RANK, .*TT_VISIBLE_DEVICES: \"([0-9,]+)\".*/\1/p" "$BINDING")
[[ -n "$HALF_CHIPS" ]] || { echo "no TT_VISIBLE_DEVICES for rank $RANK in $BINDING; regenerate it" >&2; exit 1; }
# The sub-torus: ASICs 3, 4, 7, 8 of trays 1-4 (single_bh_galaxy_subtorus_xy4_graph_descriptor.textproto). The default
# list is their device numbering on the Markham bh-glx Galaxies; on a host that numbers them differently (placement
# fails: "no embeddable MGD fallback") set A2AMM_SUBTORUS_CHIPS to that host's 16 device ids.
SUBTORUS_CHIPS=${A2AMM_SUBTORUS_CHIPS:-2,3,6,7,10,11,14,15,18,19,22,23,26,27,30,31}

rc=0
for layout in ${LAYOUTS//,/ }; do
  case "$layout" in
    line_ring) chips=$HALF_CHIPS desc=$TOPO/single_4x4_sp1_mgd.textproto ;;
    line_line) chips=$HALF_CHIPS desc=$HERE/bh_galaxy_4x4_line_line.textproto ;;
    ring_ring) chips=$SUBTORUS_CHIPS desc=models/demos/deepseek_v3_d_p/experimental_descriptors/single_bh_galaxy_subtorus_xy4_graph_descriptor.textproto ;;
    ring_line) chips=$SUBTORUS_CHIPS desc=$HERE/bh_galaxy_4x4_subtorus_ring_line.textproto ;;
    *) echo "unknown layout $layout" >&2; exit 2 ;;
  esac
  echo "===== all_to_all_matmul 4x4 $layout: TT_VISIBLE_DEVICES=$chips"
  TT_VISIBLE_DEVICES=$chips TT_MESH_GRAPH_DESC_PATH=$PWD/$desc \
    python3 -m pytest "$HERE/test_all_to_all_matmul_galaxy_4x4_bh.py" "$@" || rc=1
done
exit $rc
