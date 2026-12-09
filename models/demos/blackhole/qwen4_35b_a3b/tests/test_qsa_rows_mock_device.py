# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""P4 on the MOCK device: the REAL ``QsaPrefill`` rows pipeline (``steps()["rows_attention"]``: tables, ``indexer_score_dsa``, ``topk_large_indices``, the u32 row builder with the page-table ``gather``, ``sparse_sdpa``)
launches the stock ops with real device tensors, so every C++ validation of the ops sees the real shapes / dtypes / layouts / alignments (``sparse_sdpa_device_operation.cpp``, ``indexer_score_device_operation.cpp``,
``topk_large_indices``, ``gather``).  No kernel EXECUTES on a mock device: the values are meaningless, the chip gate is ``tests/perf/qsa/run_rows_pcc.py``; the numerics of the composition are
``test_qsa_rows_pipeline_no_device.py`` (torch stand-in).  Run through ``b-p4/run_mock_built_p4.sh`` (the built tree's runtime: stock-op JIT needs matching headers); skipped without ``P4_MOCK_BUILT=1``."""
import os
from pathlib import Path
from types import SimpleNamespace

os.environ.pop("TT_VISIBLE_DEVICES", None)
os.environ.setdefault(
    "TT_METAL_MOCK_CLUSTER_DESC_PATH",
    str(
        Path(os.environ.get("TT_METAL_HOME", "/home/ttuser/ssinghal/main/tt-metal"))
        / "tt_metal/third_party/umd/descriptors/cluster_descriptor_examples/blackhole_P150.yaml"
    ),
)

import numpy as np
import pytest
import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.ttnn.kv_rows import PagedRows
from models.demos.blackhole.qwen4_35b_a3b.ttnn.qsa_prefill import PrepStore, QsaPrefill
from models.demos.blackhole.qwen4_35b_a3b.ttnn.server.page_pool import PAGE, PairPool, reserved_pages

pytestmark = pytest.mark.skipif(
    os.environ.get("P4_MOCK_BUILT") != "1", reason="needs the built tree's runtime (b-p4/run_mock_built_p4.sh)"
)

CTX, HD, QH, IH, IDM, USERS = 2560, 256, 8, 4, 128, 2
DRAM, RM, TL = ttnn.DRAM_MEMORY_CONFIG, ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT


@pytest.fixture(scope="module")
def mesh():
    os.chdir(Path(__file__).resolve().parents[5])
    m = ttnn.open_mesh_device(ttnn.MeshShape(1, 1))
    yield m
    ttnn.close_mesh_device(m)


def up(dev, x, dtype, layout):
    return ttnn.from_torch(x, dtype=dtype, layout=layout, device=dev, memory_config=DRAM)


def layer(dev, *, paged, ksplit, sub, ctx=CTX):
    block_rows = ctx // 4 + 32
    kv_cols = 2 * HD + (32 if ksplit else 0)
    q = object.__new__(QsaPrefill)
    q.s = SimpleNamespace(
        ctx=ctx, ratio=4, topk=512, block_rows=block_rows, idx_heads=IH, idx_dim=IDM, q_heads=QH, head_dim=HD,
        rope=64, hidden=2048, proj_width=0, rm=SimpleNamespace(paged=paged),
    )  # fmt: skip
    if paged:
        pool = PairPool(reserved_pages(USERS) + USERS * (ctx // PAGE) + 9, USERS, ctx // PAGE, reserved_pages(USERS))
        np.random.default_rng(1).shuffle(pool.free)
        for lane in range(USERS):
            pool.reserve(lane, ctx)
        q.rm, rows = PagedRows(pool, ctx), pool.n_pages * PAGE
    else:
        q.rm, rows = None, USERS * ctx
    kv = up(dev, torch.randn(1, 1, rows, kv_cols).bfloat16(), ttnn.bfloat16, RM)
    idx = up(dev, torch.randn(USERS, 1, block_rows, IDM).bfloat16(), ttnn.bfloat16, TL)
    ckc = lambda **kw: ttnn.init_device_compute_kernel_config(dev.arch(), packer_l1_acc=False, **kw)  # noqa: E731
    q.chain = SimpleNamespace(
        kv_flat=kv,
        idx=idx,
        ckc_sdpa=ckc(math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=False, fp32_dest_acc_en=True),
    )
    q.ckc_idx = ckc(math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=False)
    q.dev, q.sparse, q.sdpa_chunk, q.expand, q.rows, q.sub_rows, q.kv_cols = (
        dev,
        True,
        256,
        "repeat",
        True,
        sub,
        kv_cols,
    )
    q.cos = q.sin = torch.zeros(ctx + 256, 64)
    q._store = PrepStore()
    q._prep, q._expm = q._store.prep, q._store.expm
    q._store.claim(q._sig(), q.cos, q.sin)
    q.rowmaps, q.write_mask, q.tap, q.dbg, q.t, q.idx_kw = None, None, (), {}, {}, {}
    return q


@pytest.mark.parametrize("paged", [False, True], ids=["static", "paged"])
@pytest.mark.parametrize("ksplit", [False, True], ids=["plain", "ksplit"])
@pytest.mark.parametrize("p0,t,sub", [(0, 2400, 512), (1024, 1344, 256), (2304, 200, 224 // 32 * 32), (0, 2400, 1024)])
def test_rows_attention_launches_every_stock_op_with_valid_arguments(mesh, paged, ksplit, p0, t, sub):
    q = layer(mesh, paged=paged, ksplit=ksplit, sub=sub)
    tp = q._pad_rows(t)
    steps = dict(q.steps(None, 1, p0, t))
    q.t.update(
        q8r=up(mesh, torch.randn(1, QH, tp, HD).bfloat16(), ttnn.bfloat16, TL),
        iqr=up(mesh, torch.randn(1, IH, tp, IDM).bfloat16(), ttnn.bfloat16, TL),
        kr=up(mesh, torch.zeros(1, 1, tp, HD).bfloat16(), ttnn.bfloat16, TL),
        v=up(mesh, torch.zeros(1, 1, tp, HD).bfloat16(), ttnn.bfloat16, TL),
    )
    steps["rows_attention"]()
    att = q.t.pop("att")
    assert tuple(att.shape) == (1, QH, tp, HD) and att.layout == TL and att.dtype == ttnn.bfloat16
    ttnn.deallocate(att)
    q.free_prepared()


# W3 (b-p4/p4_window_v3.sh): the same stock ops at the tier widths (slot = tier + 128), on the last chunk of the longest prompt and on an early chunk of user 1's shifted plan.
@pytest.mark.parametrize("paged", [False, True], ids=["static", "paged"])
@pytest.mark.parametrize("ksplit", [False, True], ids=["plain", "ksplit"])
@pytest.mark.parametrize(
    "tier,p0,t",
    [(32768, 28672, 4095), (65536, 61440, 4095), (131072, 126976, 4095), (131072, 1024, 3072), (131072, 8192, 4096)],
)
def test_rows_attention_launches_every_stock_op_at_the_tier_widths(mesh, paged, ksplit, tier, p0, t):
    ctx = tier + 128
    q = layer(mesh, paged=paged, ksplit=ksplit, sub=1024, ctx=ctx)
    tp = q._pad_rows(t)
    steps = dict(q.steps(None, 1, p0, t))
    q.t.update(
        q8r=up(mesh, torch.randn(1, QH, tp, HD).bfloat16(), ttnn.bfloat16, TL),
        iqr=up(mesh, torch.randn(1, IH, tp, IDM).bfloat16(), ttnn.bfloat16, TL),
        kr=up(mesh, torch.zeros(1, 1, tp, HD).bfloat16(), ttnn.bfloat16, TL),
        v=up(mesh, torch.zeros(1, 1, tp, HD).bfloat16(), ttnn.bfloat16, TL),
    )
    steps["rows_attention"]()
    att = q.t.pop("att")
    assert tuple(att.shape) == (1, QH, tp, HD) and att.layout == TL and att.dtype == ttnn.bfloat16
    ttnn.deallocate(att)
    q.free_prepared()
