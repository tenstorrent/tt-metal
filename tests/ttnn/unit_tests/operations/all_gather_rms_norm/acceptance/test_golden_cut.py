# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Golden coverage cut of all_gather_rms_norm, checked with the golden suite's own builder, oracle and tolerances.

Every case goes through eval/golden_tests/all_gather_rms_norm/helpers.prepare_all_gather_rms_norm (the golden
inputs, the pure-torch reference `pytorch_all_gather_rms_norm` and `check_output` with helpers.TOLERANCES), with the
call routed through the suite's `all_gather_rms_norm_op` fixture (source or native route, test_acceptance.py).

Coverage: every value of every axis in the op's SUPPORTED appears in at least one case (combined freely, no product):
  dtype float32 / bfloat16 / bfloat8_b; fp32_dest_acc_en True / False; layout TILE; alignment tile_aligned /
  w_non_aligned / h_non_aligned; rank 2 / 3 / 4; gamma_mode gamma / no_gamma; gamma_dtype float32 / bfloat16 / none;
  gamma_layout TILE / ROW_MAJOR / none; norm_type rms_norm / layer_norm; beta_mode beta / no_beta; memory_layout
  INTERLEAVED / HEIGHT_SHARDED / WIDTH_SHARDED; output_placement dram_interleaved / l1_interleaved / l1_sharded;
  cluster_axis 0 / 1; topology Linear / Ring; num_links 1 / 2.
Plus the smallest golden input (1, 1, 1, 384) and the largest, the most work per call, (1, 1, 2048, 1280), on both
topologies, and the golden LOOSE_CASES model calls (q_a latent, indexer k LayerNorm incl. its exact HiFi2 /
16-bit-DEST / TILE-weight call, the L1-interleaved q_a output). No INVALID cell and no EXCLUSIONS cell is used.
"""

from __future__ import annotations

import pytest
import ttnn

from tests.ttnn.unit_tests.operations.all_gather_rms_norm.agrn_ref.helpers import prepare_all_gather_rms_norm

# The route-selecting fixture every call goes through (source / native), defined once in test_acceptance.py.
from test_acceptance import all_gather_rms_norm_op  # noqa: F401

BF16, F32, BF8 = ttnn.bfloat16, ttnn.float32, ttnn.bfloat8_b
TL, RM = ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT
IL = ttnn.TensorMemoryLayout.INTERLEAVED
HS = ttnn.TensorMemoryLayout.HEIGHT_SHARDED
WS = ttnn.TensorMemoryLayout.WIDTH_SHARDED
RING, LINEAR = ttnn.Topology.Ring, ttnn.Topology.Linear

# The golden PERF FOCUS baseline (feature_spec._PHASE0): the MLA q_a latent norm.
PHASE0 = dict(
    dtype=BF16,
    fp32_dest_acc_en=True,
    layout=TL,
    gamma_mode="gamma",
    gamma_dtype=BF16,
    gamma_layout=RM,
    norm_type="rms_norm",
    beta_mode="no_beta",
    memory_layout=IL,
    output_placement="dram_interleaved",
    cluster_axis=1,
    topology=RING,
    num_links=2,
)
NO_GAMMA = dict(gamma_mode="no_gamma", gamma_dtype="none", gamma_layout="none")
LN = dict(norm_type="layer_norm", beta_mode="beta")


def _case(shape, cid, extras=None, **over):
    axes = {**PHASE0, **over}
    return pytest.param(shape, axes, extras or {}, id=cid, marks=[pytest.mark.agrn_axis(axes["cluster_axis"])])


CASES = [
    # the largest golden input (most work per call), on each topology and each cluster_axis
    _case((1, 1, 2048, 1280), "largest-ring-ax1"),
    _case(
        (1, 1, 2048, 1280),
        "largest-linear-ax0-ln-gf32tile-L1",
        cluster_axis=0,
        topology=LINEAR,
        num_links=1,
        gamma_dtype=F32,
        gamma_layout=TL,
        **LN,
    ),
    # the smallest golden input (M = 1: h_non_aligned), on each topology
    _case((1, 1, 1, 384), "smallest-ring"),
    _case((1, 1, 1, 384), "smallest-linear-ax0-nogamma-L1", cluster_axis=0, topology=LINEAR, num_links=1, **NO_GAMMA),
    # LOOSE_CASES: the q_a PERF FOCUS call, the indexer-k LayerNorm calls, the q_a call with its L1 output
    _case((1, 1, 640, 384), "qa-perf-focus"),
    _case((1, 1, 640, 32), "indexer-k-ln", **LN),
    _case(
        (1, 1, 640, 32),
        "indexer-k-model-call-hifi2-dest16",
        extras={"math_fidelity": ttnn.MathFidelity.HiFi2},
        fp32_dest_acc_en=False,
        gamma_layout=TL,
        **LN,
    ),
    _case((1, 1, 640, 384), "qa-l1-interleaved", output_placement="l1_interleaved"),
    # float32 end to end (float32 TILE gamma), batched rank 4, cluster_axis 0 on a ring
    _case((4, 1, 512, 512), "f32-batched-ax0", dtype=F32, gamma_dtype=F32, gamma_layout=TL, cluster_axis=0),
    # bfloat8_b with 16-bit DEST, LayerNorm + beta
    _case((1, 1, 640, 1792), "bf8b-dest16-ln", dtype=BF8, fp32_dest_acc_en=False, **LN),
    # W_local non-aligned, 16-bit DEST, Linear, 1 link
    _case(
        (1, 1, 64, 1000),
        "w-tail-dest16-linear",
        fp32_dest_acc_en=False,
        gamma_layout=TL,
        topology=LINEAR,
        num_links=1,
        norm_type="layer_norm",
    ),
    # rank 3 into an L1 interleaved output
    _case((1, 640, 1792), "rank3-l1-interleaved", output_placement="l1_interleaved"),
    # rank 2 HEIGHT_SHARDED -> l1_sharded (LayerNorm + beta); rank 2 WIDTH_SHARDED (ragged last shard)
    _case((640, 384), "rank2-height-sharded-ln", memory_layout=HS, output_placement="l1_sharded", **LN),
    _case((128, 8192), "rank2-width-sharded", memory_layout=WS, output_placement="l1_sharded"),
    # WIDTH_SHARDED with M non-aligned (the golden "rep" shape), no gamma
    _case(
        (1, 1, 17, 1280), "width-sharded-h-tail-nogamma", memory_layout=WS, output_placement="l1_sharded", **NO_GAMMA
    ),
    # HEIGHT_SHARDED with W non-aligned, cluster_axis 0, Linear
    _case(
        (2, 1, 128, 100),
        "height-sharded-w-tail-ax0-linear",
        memory_layout=HS,
        output_placement="l1_sharded",
        cluster_axis=0,
        topology=LINEAR,
        num_links=2,
    ),
]


@pytest.mark.parametrize(("shape", "axes", "extras"), CASES)
def test_golden_cut(shape, axes, extras, agrn_mesh, all_gather_rms_norm_op):
    mesh = agrn_mesh(axes["topology"], axes["cluster_axis"])
    call, check = prepare_all_gather_rms_norm(
        (shape,), mesh_device=mesh, extras=extras, op=all_gather_rms_norm_op, **axes
    )
    out = call()
    assert all_gather_rms_norm_op.last_dispatches == (1 if all_gather_rms_norm_op.mode == "source" else 0)
    check(out)
    mc = out.memory_config()
    placement = axes["output_placement"]
    if placement == "dram_interleaved":
        assert mc.memory_layout == IL and mc.buffer_type == ttnn.BufferType.DRAM, f"{mc}"
    elif placement == "l1_interleaved":
        assert mc.memory_layout == IL and mc.buffer_type == ttnn.BufferType.L1, f"{mc}"
    else:
        assert mc.memory_layout == axes["memory_layout"] and mc.buffer_type == ttnn.BufferType.L1, f"{mc}"
