# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""ttnn.experimental.all_to_all_matmul with topology=Linear: four Blackhole chips as a 1x4 line (no wrap link).

The box is opened as a [LINE, LINE] 1x4 mesh under FABRIC_2D, so the fabric routes position 0 -> 3 over three hops
through positions 1 and 2, as on the non-wrapping axis of a Galaxy 4x4 prefill stage. That takes a mesh graph
descriptor, which a process reads once when it opens its first mesh, so these tests run in their own pytest process:

    TT_MESH_GRAPH_DESC_PATH=tt-train/configs/mgd/bh_1_4_line_line.textproto \\
        pytest tests/ttnn/unit_tests/operations/experimental/all_to_all_matmul/test_all_to_all_matmul_line_bh.py

Without that descriptor every test here skips. The references and shapes are the ring tests' (forward, q-stem,
converse); the expected outputs do not depend on the topology.
"""

from __future__ import annotations

import os

import pytest
import torch

import ttnn
from tests.ttnn.unit_tests.operations.experimental.all_to_all_matmul import test_all_to_all_matmul_bh as fwd
from tests.ttnn.unit_tests.operations.experimental.all_to_all_matmul import test_all_to_all_matmul_converse_bh as cvs
from tt_py_test_utils_common.utility_functions import skip_for_wormhole_b0

LINE_DESCRIPTOR = "bh_1_4_line_line.textproto"
TRACE_REGION_BYTES = 1 << 20
LINEAR = ttnn.Topology.Linear


def line_device_params(payload=None, trace_region_size=None):
    """A 1x4 line: FABRIC_2D (no torus), the production Blackhole payload unless given."""
    params = {"fabric_config": ttnn.FabricConfig.FABRIC_2D, "fabric_router_config": fwd.router_config(payload)}
    if trace_region_size is not None:
        params["trace_region_size"] = trace_region_size
    return params


def line_descriptor_set():
    return os.path.basename(os.environ.get("TT_MESH_GRAPH_DESC_PATH", "")) == LINE_DESCRIPTOR


@pytest.fixture(scope="module")
def mesh_device():
    if not line_descriptor_set():
        pytest.skip(f"needs TT_MESH_GRAPH_DESC_PATH=<...>/{LINE_DESCRIPTOR} (a 1x4 line)")
    from tt_py_test_utils_common.device_params import get_updated_device_params

    params = get_updated_device_params(line_device_params(trace_region_size=TRACE_REGION_BYTES))
    params.pop("require_exact_physical_num_devices", None)
    fabric_config = params.pop("fabric_config")
    fabric_router_config = params.pop("fabric_router_config")
    ttnn.set_fabric_config(
        fabric_config,
        ttnn.FabricReliabilityMode.STRICT_INIT,
        None,
        ttnn.FabricTensixConfig.DISABLED,
        ttnn.FabricUDMMode.DISABLED,
        ttnn.FabricManagerMode.DEFAULT,
        fabric_router_config,
    )
    mesh = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(*fwd.MESH), **params)
    try:
        yield mesh
    finally:
        ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)


@pytest.fixture
def device_params():  # the ring helpers take it; the line mesh is opened above
    return {}


_blackhole = skip_for_wormhole_b0("all_to_all_matmul runs on Blackhole")


@_blackhole
@pytest.mark.parametrize("w_dtype", [ttnn.bfloat16, ttnn.bfloat8_b], ids=["w_bf16", "w_bfp8"])
@pytest.mark.parametrize("shape", fwd.FORWARD_SHAPES)
def test_line_forward_vs_reference(mesh_device, shape, w_dtype):
    B, Hl, S, K, N = shape
    x, w = fwd.forward_inputs(B, Hl, S, K, N, seed=0)
    w = fwd.quantize_like_device(w, w_dtype)
    out = fwd.forward(fwd.forward_to_mesh(x, mesh_device), fwd.weight_to_mesh(w, mesh_device, w_dtype), topology=LINEAR)
    fwd.check_forward(out, fwd.forward_reference(x, w, Hl, S), w_dtype, f"line {shape} {w_dtype}")


@_blackhole
@pytest.mark.parametrize(
    "shape",
    [
        pytest.param(fwd.KIMI, id="kimi_k31"),
        pytest.param(fwd.GLM, id="glm_53"),
        pytest.param(fwd.QSTEM_SMALL, id="small"),
    ],
)
@pytest.mark.parametrize("buffer", ["dram", "l1"])
def test_line_qstem_vs_reference(mesh_device, shape, buffer):
    H, K, R, N, S = shape
    mem = ttnn.DRAM_MEMORY_CONFIG if buffer == "dram" else ttnn.L1_MEMORY_CONFIG
    q, w = fwd.qstem_inputs(shape, seed=0)
    w = fwd.quantize_like_device(w, ttnn.bfloat16)
    w_tt = fwd.weight_to_mesh(w, mesh_device, ttnn.bfloat16)
    prefix, rope_seq = fwd.qstem(fwd.qstem_to_mesh(q, mesh_device, memory_config=mem), w_tt, shape, topology=LINEAR)
    fwd.check_qstem(prefix, rope_seq, fwd.qstem_reference(q, w, shape), ttnn.bfloat16, f"line H{H} K{K} {buffer}")


CONVERSE_CASES = [
    pytest.param(cvs.ATTN_SHAPE, cvs.W_SHAPE, id="kimi_k31"),
    pytest.param((1, 64, 160, 512), (1, 64, 512, 256), id="glm_53"),
    pytest.param(cvs.SMALL["attn_shape"], cvs.SMALL["w_shape"], id="small"),
]


@_blackhole
@pytest.mark.parametrize("attn_shape, w_shape", CONVERSE_CASES)
@pytest.mark.parametrize("buffer", ["dram", "l1"])
def test_line_converse_vs_reference(mesh_device, attn_shape, w_shape, buffer):
    mem = ttnn.DRAM_MEMORY_CONFIG if buffer == "dram" else ttnn.L1_MEMORY_CONFIG
    case = cvs.Case(mesh_device, 0, attn_shape=attn_shape, w_shape=w_shape, attn_kw={"mem": mem})
    out = cvs.converse(case.attn_tt, case.w_tt, compute_kernel_config=cvs.compute_config(), topology=LINEAR)
    cvs.check_output(out, case, tag=f"line {attn_shape} {buffer}")
    cvs.assert_inputs_untouched(case)


@_blackhole
def test_line_traced_replay_bit_identical(mesh_device):
    """The model's pair on one mesh (q-stem, then converse), eager once, then a captured trace replayed: every replay
    bit-identical to the eager outputs (a race between calls or replays would show here)."""
    shape = fwd.KIMI
    q, w = fwd.qstem_inputs(shape, seed=3)
    q_tt = fwd.qstem_to_mesh(q, mesh_device)
    w_tt = fwd.weight_to_mesh(w, mesh_device, ttnn.bfloat16)
    case = cvs.Case(mesh_device, 3, attn_kw={"mem": ttnn.L1_MEMORY_CONFIG})

    def run():
        prefix, rope_seq = fwd.qstem(q_tt, w_tt, shape, topology=LINEAR)
        out = cvs.converse(case.attn_tt, case.w_tt, compute_kernel_config=cvs.compute_config(), topology=LINEAR)
        return [prefix, rope_seq, out]

    def host(ts):
        return [[t.view(torch.int16) for t in fwd.per_device(x)] for x in ts]

    golden = host(run())
    trace_id = ttnn.begin_trace_capture(mesh_device, cq_id=0)
    traced = run()
    ttnn.end_trace_capture(mesh_device, trace_id, cq_id=0)
    try:
        for i in range(5):
            ttnn.execute_trace(mesh_device, trace_id, cq_id=0, blocking=True)
            for a, b in zip(host(traced), golden):
                assert all(torch.equal(x, y) for x, y in zip(a, b)), f"replay {i} differs from the eager outputs"
    finally:
        ttnn.release_trace(mesh_device, trace_id)


@_blackhole
@pytest.mark.parametrize("direction", ["forward", "converse"])
def test_line_ring_refused(mesh_device, direction, expect_error):
    """topology=Ring on a line: the wrap hop is routed through the other neighbours, so there is no wrap link."""
    if direction == "forward":
        B, Hl, S, K, N = (1, 4, 256, 64, 128)
        x, w = fwd.forward_inputs(B, Hl, S, K, N, seed=0)
        args = (fwd.forward_to_mesh(x, mesh_device), fwd.weight_to_mesh(w, mesh_device, ttnn.bfloat16))
        kw = dict(cluster_axis=fwd.CLUSTER_AXIS)
    else:
        case = cvs.Case(mesh_device, 0, **cvs.SMALL)
        args = (case.attn_tt, case.w_tt)
        kw = dict(cluster_axis=cvs.CLUSTER_AXIS, in_dim=2, out_dim=1)
    with expect_error(ValueError, "no wrap link"):
        ttnn.experimental.all_to_all_matmul_resources(*args, topology=ttnn.Topology.Ring, **kw)


@_blackhole
@pytest.mark.parametrize("S, row_blocks", [(1280, 2), (2560, 4)], ids=["S1280_rb2", "S2560_rb4"])
@pytest.mark.parametrize("shape", [fwd.KIMI, fwd.GLM], ids=["kimi_k31", "glm_53"])
def test_line_qstem_row_blocks(mesh_device, shape, S, row_blocks):
    """q-stem row blocks on a line: the reference, and bit-identical to one block."""
    H, K, R, N, _ = shape
    shape = (H, K, R, N, S)
    q, w = fwd.qstem_inputs(shape, seed=60)
    q_tt = fwd.qstem_to_mesh(q, mesh_device)
    w_tt = fwd.weight_to_mesh(w, mesh_device, ttnn.bfloat16)
    one = [fwd.per_device(x) for x in fwd.qstem(q_tt, w_tt, shape, topology=LINEAR)]
    outs = fwd.qstem(q_tt, w_tt, shape, topology=LINEAR, row_blocks=row_blocks)
    fwd.check_qstem(*outs, fwd.qstem_reference(q, w, shape), ttnn.bfloat16, f"line {row_blocks} row blocks")
    for x, y in zip((fwd.per_device(t) for t in outs), one):
        for d, (a, b) in enumerate(zip(x, y)):
            assert torch.equal(a.view(torch.int16), b.view(torch.int16)), f"device {d}: differs from one block"


@_blackhole
@pytest.mark.parametrize("row_blocks", [4, 5])
@pytest.mark.parametrize(
    "attn_shape, w_shape",
    [((1, 96, 640, 512), (1, 96, 512, 128)), ((1, 64, 640, 512), (1, 64, 512, 256))],
    ids=["kimi_k31_10k", "glm_53_10k"],
)
def test_line_converse_row_blocks(mesh_device, attn_shape, w_shape, row_blocks):
    """Converse row blocks on a line (the end chips' fabric_tx cores carry several destinations): the reference, and
    bit-identical to one block, twice in a row."""
    case = cvs.Case(mesh_device, 61, attn_shape=attn_shape, w_shape=w_shape)
    kw = dict(compute_kernel_config=cvs.compute_config(), topology=LINEAR)
    one = cvs.read_back(cvs.converse(case.attn_tt, case.w_tt, **kw))
    for i in range(2):
        out = cvs.converse(case.attn_tt, case.w_tt, row_blocks=row_blocks, **kw)
        got = cvs.check_output(out, case, tag=f"line {row_blocks} row blocks #{i}")
        for chip, (a, b) in enumerate(zip(got, one)):
            assert torch.equal(a, b), f"#{i} chip {chip}: differs from one block"


@_blackhole
def test_line_converse_row_blocks_fit_larger_chunk(mesh_device):
    """T = 4096 tokens per chip (GLM-5.3 heads, DRAM output) on a line, with 4 row blocks."""
    case = cvs.Case(mesh_device, 62, attn_shape=(1, 64, 4096, 512), w_shape=(1, 64, 512, 256))
    out = cvs.converse(
        case.attn_tt,
        case.w_tt,
        compute_kernel_config=cvs.compute_config(),
        topology=LINEAR,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        row_blocks=4,
    )
    cvs.check_output(out, case, tag="line T=4096 4 row blocks", buffer=ttnn.BufferType.DRAM)
