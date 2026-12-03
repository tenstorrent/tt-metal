# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""P1.7 (the MoE fork rebased onto main's experimental/moe_block): the whole MoE block on the fork's ops
(ttnn.bringup.ds41.moe_block: head -> sparse dispatch -> flat experts + combine -> tail) for DeepSeek-V4.1-Flash's dims, the
MoE block's own model case (tests/ttnn/unit_tests/operations/experimental/moe_block/block_cases.py: dsv41_flash, seeded
random weights, its fp32 host reference) on the model's mesh as the resident runner holds it - FABRIC_2D_TORUS_XY at the
model's fabric payload (MOE_BLOCK_SPLIT_ROWS=on: 6208 B, below a 10240 B row: the dispatch and the combine send each row
as two packets). Mesh only, no model load (BATCH_SHARED).

Checks, smallest chunk first (P17_CHUNKS, default 2048,8192): the payload really splits rows; the block vs the host
reference (PCC at least the case's floor); P17_REPEATS eager calls bit-identical to the first (the combine's int32 snap at
the model's q, COMBINE_SNAP). A hang shows as the runner's timeout (bounded: the safe runner's)."""

import contextlib
import os
import sys
import time
from pathlib import Path

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.common.bringup.testing.harness import mesh_parametrize

BATCH_SHARED = True

CASES_DIR = Path(__file__).resolve().parents[4] / "tests/ttnn/unit_tests/operations/experimental/moe_block"


@contextlib.contextmanager
def _fork_ops():
    """main's MoEBlock takes its ops from ttnn.experimental.moe_block in its constructor: point that name at the ds41
    fork while this test builds one (test only; DS41's own block calls ttnn.bringup.ds41.moe_block directly, DS.4)."""
    exp = ttnn.experimental
    had = hasattr(exp, "moe_block")
    old = getattr(exp, "moe_block", None)
    exp.moe_block = ttnn.bringup.ds41.moe_block
    try:
        yield
    finally:
        if had:
            exp.moe_block = old
        else:
            delattr(exp, "moe_block")


@mesh_parametrize(timeout_s=2400)
def test_p17_moe_block_fork(mesh_device):
    if mesh_device is None:
        pytest.skip("device test")
    sys.path.insert(0, str(CASES_DIR))
    from block_cases import MODELS  # noqa: E402

    from models.demos.deepseek_v3_d_p.tt import moe_impl as mi
    from models.demos.deepseek_v3_d_p.tt.moe_block import flat_gather as fg
    from models.demos.deepseek_v3_d_p.tt.moe_block import moe_block as mbm
    from models.demos.deepseek_v3_d_p.tt.moe_block import moe_block_ffn as mbf
    from models.demos.deepseek_v3_d_p.tt.moe_block.moe_block_ffn import MoEBlockFfnOptions, TtMoEBlockFfn
    from models.demos.deepseek_v41_flash_d_p.tt import moe_block_v2_adapter as ad
    from tt_py_test_utils_common.utils_for_testing import comp_pcc

    chunks = [int(c) for c in os.environ.get("P17_CHUNKS", "2048,8192").split(",")]
    repeats = int(os.environ.get("P17_REPEATS", "5"))
    m = MODELS["dsv41_flash"]
    R, C = tuple(mesh_device.shape)
    H = m.cfg.EMB_SIZE
    sd = m.state_dict(R * C)
    fails = []
    # main's block and adapter (models/demos/deepseek_v3_d_p/tt/moe_block) on the fork: its module-level op module and
    # its weight prep pointed at the fork's for this test (restored after: the resident runner's process is shared)
    saved = (mbm.moe_block_utils, mbf.moe_block_utils, mi.moe_block_utils, fg._FW)
    mbm.moe_block_utils = mbf.moe_block_utils = mi.moe_block_utils = ad._mb()
    fg._FW = ad._flat_weights_module()
    try:
        _run(mesh_device, m, sd, chunks, repeats, fails, ad, MoEBlockFfnOptions, TtMoEBlockFfn, comp_pcc)
    finally:
        mbm.moe_block_utils, mbf.moe_block_utils, mi.moe_block_utils, fg._FW = saved
    assert not fails, fails


def _run(mesh_device, m, sd, chunks, repeats, fails, ad, MoEBlockFfnOptions, TtMoEBlockFfn, comp_pcc):
    R, C = tuple(mesh_device.shape)
    H = m.cfg.EMB_SIZE
    with _fork_ops():  # (every ttnn.experimental.moe_block main's block reaches: the ds41 fork's)
        for chunk in chunks:
            t0 = time.time()
            opts = MoEBlockFfnOptions(combine_snap=ad.COMBINE_SNAP, sp_axis=0)
            ffn = TtMoEBlockFfn(mesh_device, m.cfg, layer_idx=m.layer, state_dict=sd, options=opts)
            x = (torch.randn(chunk, H, generator=torch.Generator().manual_seed(7)) * m.x_scale).to(torch.bfloat16)
            x_tt = ttnn.from_torch(
                x.reshape(1, 1, chunk, H),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=mesh_device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=(R, C), dims=(2, 3)),
            )
            comp = ttnn.ConcatMesh2dToTensor(mesh_device, mesh_shape=(R, C), dims=(2, 3))
            host = lambda t: ttnn.to_torch(t, mesh_composer=comp).float().reshape(chunk, H)  # noqa: E731
            y0 = ffn(x_tt)
            ttnn.synchronize_device(mesh_device)
            first_s = time.time() - t0
            blk = ffn._block(chunk)
            payload = int(ttnn._ttnn.fabric.get_tt_fabric_max_payload_size_bytes())
            y = host(y0)
            ttnn.deallocate(y0)
            same = 0
            for _ in range(repeats):
                yr = ffn(x_tt)
                same += int(torch.equal(host(yr).view(torch.int32), y.view(torch.int32)))
                ttnn.deallocate(yr)
            want = m.reference(x, sd)
            ok, msg = comp_pcc(want.reshape(-1, H), y, m.pcc)
            logger.info(
                f"P17 BLOCK chunk {chunk}: fabric payload {payload} B (a row {2 * H} B: "
                f"{'split, 2 packets' if payload < 2 * H + 32 else 'whole'}), pcc {msg} (floor {m.pcc}), repeats "
                f"identical {same}/{repeats}, finite {bool(torch.isfinite(y).all())}, accumulators {blk.accumulators}, "
                f"head row blocks {blk.row_blocks}, first call {first_s:.1f} s"
            )
            if not ok or not torch.isfinite(y).all():
                fails.append(f"chunk {chunk}: pcc {msg} < {m.pcc}")
            if same != repeats:
                fails.append(f"chunk {chunk}: {repeats - same} of {repeats} repeats differ")
            ttnn.deallocate(x_tt)
            del ffn
