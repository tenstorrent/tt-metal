#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# MiniMax-M4 prefill device tests (pytest, marker m4_silicon) on ONE galaxy column opened as the [8,1] SP8 x TP1
# Y-torus stage, the way they ran in bring-up (jobs/m4_unit_col.sh). Extra args go to pytest.
#   TT_VISIBLE_DEVICES  the column's 8 chips in ring order [probed: rank 0 of gen_pipeline_binding --layout 8x1;
#                       per galaxy: another galaxy enumerates differently and a wrong map builds a non-ring silently]
set -euo pipefail
: "${TT_METAL_HOME:?TT_METAL_HOME must be set}"
cd "${TT_METAL_HOME}"
export PYTHONPATH="${TT_METAL_HOME}${PYTHONPATH:+:${PYTHONPATH}}" ARCH_NAME="${ARCH_NAME:-blackhole}"
HERE=models/demos/minimax_m4/scripts/ci
if [ -z "${TT_VISIBLE_DEVICES:-}" ]; then
  out=$(mktemp -d)/cols.yaml
  python3 models/demos/deepseek_v3_d_p/utils/gen_pipeline_binding.py --layout 8x1 \
    --template models/demos/common/prefill/runners/topology_configuration/pipeline_prefill_request_intragalaxy_4rank_8x1_torus_y.yaml \
    --out "${out}" >&2
  TT_VISIBLE_DEVICES=$(python3 -c "import yaml,sys; print({x['rank']: x['env_overrides']['TT_VISIBLE_DEVICES'] for x in yaml.safe_load(open(sys.argv[1]))['rank_bindings']}[0])" "${out}")
fi
export TT_VISIBLE_DEVICES TT_MESH_GRAPH_DESC_PATH=${TT_METAL_HOME}/${HERE}/m4_galaxy_col_8x1_torus_y_mgd.textproto
echo "M4 device tests on column ${TT_VISIBLE_DEVICES}"
exec pytest -m "m4_silicon and not m4_probe" models/demos/minimax_m4/tests "$@"
