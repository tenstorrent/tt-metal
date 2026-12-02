# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Both readers on ONE gate | up tensor a chip, on the mesh (goal50/SHARED_EXPERTS.md step 3's precondition): the
decode MLP half (fused/layer_mlp, the 8-chip-group layout) streaming a layer's expert container in the SHARED order
(fused/moe/prepare.py format 2, created DRAM-interleaved; the define HY4_GATE_UP_SHARED), and the prefill stack's
routed-expert op reading the same tensor through its 64 per-expert views.

    test_decode_shared[order, rung]   layer_mlp/tests/test_split.py's test_rung (checkpoint layer, one step of
                                      golden rows, check_step: per-chip partials against exact arithmetic on the
                                      chip's own BFP4 share, F against the two-stage sum, the picks) with the
                                      gate | up stream of either order; the two orders' F compared (the second to run)
    on the full mesh with the shared order, after the step: unified_routed_expert_moe on every chip over views of
    the tensor decode has just streamed (and of the layer's shared-order down tensor), rows against the golden of the
    chip's slice; and the DRAM a chip gets back when the format-1 gate | up stream is not loaded.

    HY4_SHARED_STREAMS=<dir of the format-2 files> (prepare.py --order shared --kinds gate_up down)
    HY4_MOCK=1 ... ; then on the board -k "shared and solo", pair_row, pair_col, first, each alone with -x
Log lines start with HY4_G50S."""

import os
from pathlib import Path

import pytest
import torch
from loguru import logger

import ttnn
from models.experimental.hy4_preview.fused.layer_mlp.program import MlpLayer, is_mock, load_streams
from models.experimental.hy4_preview.fused.layer_mlp.tests.test_mlp_layer import (
    FIRST_WAIT,
    RUNGS,
    Weights,
    check_step,
    galaxy,
    golden_layer,
)
from models.experimental.hy4_preview.fused.layer_mlp.tests.test_split import ARENA, GROUPED, run_step
from models.experimental.hy4_preview.fused.moe import layout as L
from models.experimental.hy4_preview.fused.moe import prepare
from models.experimental.hy4_preview.tests.common import pcc

LAYER = int(os.environ.get("HY4_SHARE_LAYER", "1"))
SHARED = os.environ.get("HY4_SHARED_STREAMS", "generated/hy4_preview/share/moe_shared")
DUMP = Path(os.environ.get("HY4_SHARE_DUMP", "generated/hy4_preview/share/dump"))
ROUTED = 64
ORDER_DEFINES = {
    "paired": [],
    "shared": [("HY4_GATE_UP_SHARED", "1")],
    "shared_all": [("HY4_GATE_UP_SHARED", "1"), ("HY4_DOWN_SHARED", "1")],
}


def dram_free(mesh_device):
    try:
        return int(ttnn.get_memory_view(mesh_device, ttnn.BufferType.DRAM).total_bytes_free_per_bank) * L.BANKS
    except Exception as e:  # noqa: BLE001 (a measurement: never the reason a run fails)
        logger.info(f"HY4_G50S no DRAM view of the mesh: {e}")
        return None


def prefill_op_on_views(mesh_device, w_gate_up, w_down, layer, chips=(0, 6, 31), tokens=64, experts=(0, 5, 63)):
    """The prefill routed-expert op on every chip over 64 views of the two shared-order tensors: `tokens` rows for
    each of `experts` (local ids), the same x on every chip; the rows of `chips` against the golden of their slice."""
    from models.demos.deepseek_v3_d_p.tt.moe.tt_routed_expert import COMPUTE_KERNEL_CONFIG_LOFI

    gate, up, down = L.expert_views(w_gate_up, w_down, ROUTED)
    rows = len(experts) * tokens
    x = torch.randn(rows, L.HIDDEN, generator=torch.Generator().manual_seed(7)).to(torch.bfloat16).float()
    buf = torch.zeros(max(rows, 4096), L.HIDDEN)
    buf[:rows] = x
    rep = ttnn.ReplicateTensorToMesh(mesh_device)
    counts, offsets = torch.zeros(1, 256, dtype=torch.int32), torch.zeros(1, 256, dtype=torch.int32)
    for i, e in enumerate(experts):
        counts[0, e], offsets[0, e] = tokens, i * tokens
    u32 = lambda t: ttnn.from_torch(
        t,
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh_device,
        mesh_mapper=rep,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    tx = ttnn.from_torch(
        buf,
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh_device,
        mesh_mapper=rep,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    out = ttnn.experimental.deepseek_prefill.unified_routed_expert_moe(
        tx,
        u32(offsets),
        u32(counts),
        u32(torch.arange(ROUTED, dtype=torch.int32).reshape(1, ROUTED)),
        gate,
        up,
        down,
        max_dispatched_tokens_per_expert=4096,
        compute_kernel_config=COMPUTE_KERNEL_CONFIG_LOFI,
        activation=ttnn.RoutedExpertActivation.ClampedSiluGlu,
    )
    if is_mock():
        logger.info("HY4_G50S prefill op on the views of the mesh tensors: built (mock)")
        return
    ttnn.synchronize_device(mesh_device)
    got = ttnn.to_torch(out, mesh_composer=ttnn.ConcatMeshToTensor(mesh_device, dim=0)).float()
    got = got.reshape(mesh_device.get_num_devices(), -1, L.HIDDEN)[:, :rows]
    gate_up_w, down_w = prepare.layer_experts(layer, shared=True)
    q = lambda w: L.bfp4_round(w.transpose(1, 2)).transpose(1, 2)
    for chip in chips:
        g, u, d = prepare.chip_weights(gate_up_w, down_w, GROUPED, chip)
        want = torch.zeros(rows, L.HIDDEN)
        for i, e in enumerate(experts):
            xe = x[i * tokens : (i + 1) * tokens].double()
            qg, qu, qd = (q(w[e : e + 1])[0].double() for w in (g, u, d))
            want[i * tokens : (i + 1) * tokens] = (L.swiglu(xe @ qg.T, xe @ qu.T) @ qd.T).float()
        p = pcc(want, got[chip])
        logger.info(
            f"HY4_G50S prefill op on the views of the tensor decode streams, chip {chip} (group {chip % 4}, slice "
            f"{chip // 4}): PCC {p:.5f} against the golden of the slice, max abs error "
            f"{(want - got[chip]).abs().max():.4f} (rms {want.pow(2).mean().sqrt():.4f})"
        )
        assert p > 0.99, chip


@galaxy
@pytest.mark.parametrize("rung", list(RUNGS))
@pytest.mark.parametrize("order", ["shared", "paired", "shared_all"])
def test_decode_shared(mesh_device, order, rung):
    """order shared: gate | up in the shared order; shared_all: the down stream as well (HY4_DOWN_SHARED: decode
    reads BOTH shared tensors, no stream of its own); paired: the present order."""
    layer = LAYER
    hf = golden_layer(layer)
    w = Weights(layer)
    shared = order != "paired"
    free0 = dram_free(mesh_device)
    if shared:
        tensors = prepare.load_shared(mesh_device, SHARED, layer, GROUPED, kinds=("gate_up", "down"))
        free1 = dram_free(mesh_device)
        w_gate_up = tensors["gate_up"]
        if order == "shared_all":
            w_down = tensors["down"]
        else:
            _, w_down = load_streams(mesh_device, layer, split=GROUPED)  # (decode's own down: format 1)
            ttnn.deallocate(_)
    else:
        w_gate_up, w_down = load_streams(mesh_device, layer, split=GROUPED)
    if free0 is not None and shared:
        logger.info(
            f"HY4_G50S DRAM a chip, layer {layer}: the shared-order gate | up tensor {(free0 - free1) / 1e6:.1f} MB "
            f"with the shared-order down tensor ({w_gate_up.shape[-2] * 256 // 1024 * 576 / 1e6:.1f} MB gate | up "
            f"alone, {tensors['down'].shape[-2] * L.HIDDEN // 1024 * 576 / 1e6:.1f} MB down)"
        )
    mlp = MlpLayer(
        mesh_device,
        chips=RUNGS[rung],
        wait_limit=FIRST_WAIT,
        split=GROUPED,
        moe_defines=ORDER_DEFINES[order],
        **ARENA,
    )
    mlp.set_layer(layer, [w.site], 0, w.gamma, w.router_w, w.router_b, streams=(w_gate_up, w_down))
    rows = slice(0, 8)
    streams = hf["streams_mid"][rows].float()
    if is_mock():
        mlp.set_streams(streams)
        mlp.run()
        mlp.run_post()
        if shared and RUNGS[rung] is None:
            prefill_op_on_views(mesh_device, w_gate_up, tensors["down"], layer)
        return
    run_step(mlp, mesh_device, streams)
    check_step(mlp, w, hf, rows, f"{GROUPED} {order} order {rung} L{layer} rows 0..7", full=RUNGS[rung] is None)
    f = mlp.read_root()["f"]
    DUMP.mkdir(parents=True, exist_ok=True)
    torch.save(f, DUMP / f"f_L{layer}_{rung}_{order}.pt")
    for name in ORDER_DEFINES:
        other = DUMP / f"f_L{layer}_{rung}_{name}.pt"
        if name != order and other.is_file():
            o = torch.load(other)
            logger.info(
                f"HY4_G50S decode MLP half {rung} L{layer}: F of order {order} against F of order {name}: "
                f"{int((o != f).sum())} of {f.numel()} elements differ, max {(o - f).abs().max().item():.3e}"
            )
            assert torch.equal(o, f), "the orders hold the same tiles"
    if shared and RUNGS[rung] is None:
        prefill_op_on_views(mesh_device, w_gate_up, tensors["down"], layer)


@galaxy
def test_shared_layers(mesh_device):
    """fused/moe/shared.py: the tensors of a list of layers from the format-2 files, each once, and the registry the
    prefill stack's block builder reads."""
    from models.demos.deepseek_v3_d_p.tt.hy4 import shared_experts as stack
    from models.experimental.hy4_preview.fused.moe import shared as SH

    free0 = dram_free(mesh_device)
    layers = SH.SharedLayers(mesh_device, [LAYER], root=SHARED)
    assert LAYER in layers and stack.registered(LAYER) is None
    layers.register()
    t = stack.registered(LAYER)
    assert t is not None and t.gate_up is layers.gate_up(LAYER) and t.down is layers.down(LAYER) and t.routed == ROUTED
    gate, up, down = t.views(L.HIDDEN)
    stride = 2 * L.HIDDEN // 32 * 576
    assert gate[5].buffer_address() == t.gate_up.buffer_address() + 5 * stride
    assert up[5].buffer_address() == t.gate_up.buffer_address() + 5 * stride + stride // 2
    if free0 is not None:
        used = free0 - dram_free(mesh_device)
        logger.info(
            f"HY4_G50S SharedLayers([{LAYER}]): {used / 1e6:.1f} MB of DRAM a chip ({layers.bytes_per_chip() / 1e6:.1f} "
            f"MB by its shapes); 3 x {ROUTED} views, no allocation"
        )
        assert used == layers.bytes_per_chip()
    layers.close()
    assert stack.registered(LAYER) is None


@galaxy
@pytest.mark.parametrize("order", list(ORDER_DEFINES))
def test_decode_shared_latency(mesh_device, order):
    """The MLP half on the 32 chips as layer_mlp/tests/test_split.py test_latency times it (zero expert weights, the
    crafted router replaying recorded picks, 8 calls per trace), with the streams of each order: what the shared
    orders cost a decode layer. One job runs the three orders one after the other."""
    from models.experimental.hy4_preview.fused.common import tracing
    from models.experimental.hy4_preview.fused.layer_mlp.program import E, HIDDEN
    from models.experimental.hy4_preview.fused.layer_mlp.tests.test_mlp_layer import site_params
    from models.experimental.hy4_preview.fused.layer_mlp.tests.test_split import (
        crafted_streams,
        recorded_cases,
        zero_streams,
    )

    mlp = MlpLayer(mesh_device, split=GROUPED, wait_limit=FIRST_WAIT, moe_defines=ORDER_DEFINES[order], **ARENA)
    if is_mock():
        streams = tuple(L.to_device_stream(mesh_device, torch.zeros(64, 256)) for _ in range(2))
    else:
        w_gate_up, w_down = zero_streams(mesh_device, GROUPED)  # (zeros: either order of gate | up)
        if order == "shared_all":
            ttnn.deallocate(w_down)
            w_down = L.to_device_shared(mesh_device, torch.zeros(66 * 256, L.HIDDEN))
        streams = (w_gate_up, w_down)
    mlp.set_layer(1, [site_params(1)], 0, torch.ones(HIDDEN), torch.eye(E, HIDDEN), torch.zeros(E), streams=streams)
    if is_mock():
        mlp.run(post=True)
        return
    out = {}
    for U, (picks, groups, where, standing) in dict(recorded_cases()).items():
        U = len({e for row in picks for e in row})
        mlp.set_streams(crafted_streams(picks))
        mlp.set_f(torch.zeros(L.ROWS, HIDDEN))
        ttnn.synchronize_device(mesh_device)
        run = lambda: mlp.run(post=True)
        run()
        ttnn.synchronize_device(mesh_device)
        status = mlp.status()
        assert not status, f"U={U}: words not at rest: {status}"
        ids = mlp.read_chip(mlp.topo.root)["ids"]
        assert all(sorted(ids[r].tolist()) == sorted(picks[r]) for r in range(L.ROWS)), f"U={U}: picks {ids.tolist()}"
        best = min(tracing.traced_ms(mesh_device, run, calls=8)["replay_ms"] * 1e3 for _ in range(3))
        assert not mlp.status()
        out[f"U={U} groups {groups}"] = round(best, 1)
    logger.info(
        f"HY4_G50S decode MLP half latency, order {order}, us per call (8 calls per trace, min of 3 traces): {out}"
    )
