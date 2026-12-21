# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The speculative verify step (T tokens per step: 2 for MTP, 8 for DFlash 2) on a TP8 stage.

* ``test_verify_step_from_packet``: the step's position inputs built on device from a packet
  (``VerifyStep.from_packet``, what the traced pipeline runs) equal the host-built ``VerifyStep.make``.
* ``test_moe_rows``: the single-op MoE (``fused_experts`` with its in-op router) on T tokens at once, as
  one [T, 32]-tile row block written straight into the verify residual layout, against the one-token op per row.

    pytest models/experimental/glm53/tests/decode/test_verify_step.py
"""

from __future__ import annotations

import pytest
import torch

import ttnn
from models.experimental.glm53.tests.helpers import CHECKPOINT_SKIP, PP_CACHE, SNAPSHOT, pcc
from models.experimental.glm53.tt.common import DRAM, RM, TL, TPContext, WeightLoader
from models.experimental.glm53.tt.config import Glm53Config
from models.experimental.glm53.tt.decode.attention import DecodeStep, VerifyStep

MAX_SEQ = 4096


def _host(t: ttnn.Tensor) -> torch.Tensor:
    return ttnn.to_torch(ttnn.get_device_tensors(t)[0])


@pytest.mark.parametrize("T", [2, 8], ids=["t2", "t8"])
@pytest.mark.parametrize("pos", [0, 5, 63, 2046, 4000])
def test_verify_step_from_packet(column, pos, T) -> None:
    ctx = TPContext(column)
    cfg = Glm53Config.from_json(SNAPSHOT)
    tables = DecodeStep.rope_tables(ctx, cfg, MAX_SEQ)
    pkt = torch.zeros(1, 1, 1, 16, dtype=torch.int32)
    pkt[..., 0], pkt[..., 1], pkt[..., 2] = 7, pos, 9
    got = VerifyStep.from_packet(cfg, ctx.upload(pkt, ttnn.int32, RM), tables, tokens=T)
    want = VerifyStep.make(ctx, cfg, pos, tokens=T)
    for name in ("pos", "cur_pos", "num_keys", "valid", "lengths", "cos_rows", "sin_rows"):
        g, w = _host(getattr(got, name)), _host(getattr(want, name))
        assert g.dtype == w.dtype, f"{name}: dtype {g.dtype} != {w.dtype}"
        assert torch.equal(g.reshape(w.shape) if g.numel() == w.numel() else g, w), f"{name}: {g} != {w}"
        dg, dw = getattr(got, name).dtype, getattr(want, name).dtype
        assert dg == dw, f"{name}: device dtype {dg} != {dw}"


@CHECKPOINT_SKIP
@pytest.mark.parametrize("T", [2, 4, 8], ids=["t2", "t4", "t8"])
def test_moe_rows(column, T) -> None:
    """T token rows (one [T, 32]-tile row block; the in-op router scores, ranks and top-k's each row on its own)
    against the one-row op per row."""
    from models.experimental.glm53.reference.checkpoint import shard_headers
    from models.experimental.glm53.tt.decode.moe import GLM53MoE
    from models.experimental.glm53.tt.weights import LayerSource

    ctx = TPContext(column)
    dev = ctx.device
    cfg = Glm53Config.from_json(SNAPSHOT)
    layer = 3
    moe = GLM53MoE(
        ctx, cfg, LayerSource(layer, SNAPSHOT, shard_headers(SNAPSHOT)), WeightLoader(ctx, PP_CACHE, f"L{layer}")
    )
    assert moe.single_op, "the verify MoE is the single-op fused_experts"
    d = cfg.hidden_size
    torch.manual_seed(0)
    x = torch.randn(1, 1, T, d)
    grid = ttnn.num_cores_to_corerangeset(64, dev.compute_with_storage_grid_size(), row_wise=True)
    vmem = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(grid, [T, d // 64], ttnn.ShardOrientation.ROW_MAJOR),
    )
    x2 = ttnn.from_torch(
        x,
        dtype=ttnn.bfloat16,
        layout=TL,
        tile=ttnn.Tile([T, 32]),
        device=dev,
        memory_config=DRAM,
        mesh_mapper=ctx.replicate(),
    )
    got = moe.decode_rows(x2, vmem)
    assert tuple(got.shape) == (1, 1, T, d) and got.get_tile().tile_shape == [T, 32], (got.shape, got.get_tile())
    got_c = [ttnn.to_torch(t).float().reshape(T, d) for t in ttnn.get_device_tensors(got)]
    for b in range(T):
        xr = ctx.upload(x[:, :, b : b + 1], ttnn.bfloat16, RM)
        want_c = [ttnn.to_torch(t).float().reshape(d) for t in ttnn.get_device_tensors(moe.decode_row(xr))]
        for c in range(ctx.tp):
            p = pcc(got_c[c][b], want_c[c])
            assert p > 0.9999, f"row {b} chip {c}: pcc {p:.6f} vs the one-row op"


@CHECKPOINT_SKIP
@pytest.mark.parametrize("T", [2, 8], ids=["t2", "t8"])
def test_dense_mlp_rows(column, T) -> None:
    """The dense MLP (layer 0) on both tokens: gate / up with the SwiGLU fused into the matmul, then down reading that
    output in place, from x written in the norm's output layout; each chip's partial sum against torch on the same
    bf8 weights."""
    from models.experimental.glm53.reference.checkpoint import shard_headers
    from models.experimental.glm53.tt.decode.mlp import GLM53MLP
    from models.experimental.glm53.tt.weights import LayerSource

    ctx = TPContext(column)
    dev = ctx.device
    cfg = Glm53Config.from_json(SNAPSHOT)
    src = LayerSource(0, SNAPSHOT, shard_headers(SNAPSHOT))
    mlp = GLM53MLP(ctx, src, "mlp", WeightLoader(ctx, PP_CACHE, "L0"), cfg.swiglu_limit, "mlp")
    d, t = cfg.hidden_size, T
    torch.manual_seed(0)
    x = torch.randn(1, 1, t, d)
    xt = ttnn.from_torch(
        x,
        dtype=ttnn.bfloat16,
        layout=TL,
        tile=ttnn.Tile([t, 32]),
        device=dev,
        memory_config=mlp.rows_a_mem(t),
        mesh_mapper=ctx.replicate(),
    )
    got = mlp.decode_rows(xt)
    assert tuple(got.shape) == (1, 1, t, d) and got.get_tile().tile_shape == [t, 32], (got.shape, got.get_tile())
    assert got.memory_config().memory_layout == ttnn.TensorMemoryLayout.WIDTH_SHARDED
    bf8 = lambda w: ttnn.to_torch(ttnn.from_torch(w.float(), dtype=ttnn.bfloat8_b, layout=TL)).float()
    xb = x.to(torch.bfloat16).float().reshape(t, d)
    g = src["mlp.gate_proj.weight"].float().t().chunk(ctx.tp, 1)
    u = src["mlp.up_proj.weight"].float().t().chunk(ctx.tp, 1)
    dn = src["mlp.down_proj.weight"].float().t().chunk(ctx.tp, 0)
    for c, dt in enumerate(ttnn.get_device_tensors(got)):
        r = lambda v: v.to(torch.bfloat16).float()  # the device keeps gate / up and the SwiGLU output in bf16
        h = r(torch.nn.functional.silu(r(xb @ bf8(g[c]))) * r(xb @ bf8(u[c])))
        want = h @ bf8(dn[c])
        gc = ttnn.to_torch(dt).float().reshape(t, d)
        for b in range(t):
            p = pcc(gc[b], want[b])
            assert p > 0.9999, f"row {b} chip {c}: pcc {p:.6f}"
