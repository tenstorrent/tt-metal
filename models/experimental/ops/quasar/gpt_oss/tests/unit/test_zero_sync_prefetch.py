# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Quasar W4.1a: trace-safe zero-sync tensor prefetcher tests (eager and trace capture/replay)."""

import pytest
import torch
from loguru import logger

import ttnn
from models.common.utility_functions import is_quasar
from models.experimental.ops.quasar.gpt_oss.tt import prefetch
from models.experimental.ops.quasar.gpt_oss.utils.general_utils import get_compute_grid_size

from ..test_factory import parametrize_mesh_with_fabric


def _pcc(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float().reshape(-1)
    bf = b.float().reshape(-1)
    assert torch.isfinite(af).all(), "device output contains NaN/Inf"
    am = af - af.mean()
    bm = bf - bf.mean()
    denom = am.norm() * bm.norm()
    if float(denom) == 0.0:
        return 1.0 if torch.equal(af, bf) else 0.0
    return float(torch.dot(am, bm) / denom)


def _require_zero_sync_prefetcher(device):
    if not is_quasar():
        pytest.skip("zero-sync prefetcher test requires Quasar")
    if tuple(device.shape) != (1, 1):
        pytest.skip("zero-sync prefetcher test targets 1x1 Quasar mesh")
    if not (
        hasattr(ttnn.experimental, "is_tensor_prefetcher_supported")
        and ttnn.experimental.is_tensor_prefetcher_supported(device)
    ):
        pytest.skip("tensor prefetcher is not available on this device")
    if not prefetch.zero_sync_enabled():
        pytest.skip("signal_tensor_prefetcher / queue_tensor_prefetcher_wait_for_signal unavailable")
    nodes = prefetch.num_prefetch_nodes(device)
    grid = get_compute_grid_size(device)
    if grid.x * grid.y < nodes:
        pytest.skip(f"prefetch needs {nodes} compute nodes; grid is {grid.x}x{grid.y}")


def _mask_tensor(E: int, active: tuple[int, ...]) -> torch.Tensor:
    m = torch.zeros(1, 1, 1, E, dtype=torch.bfloat16)
    m[..., list(active)] = 1.0
    return m


def _setup_sparse_case(device):
    E, M, K, N = 8, 32, 64, 64
    torch.manual_seed(101)
    pt_a = torch.randn(1, 1, M, K, dtype=torch.bfloat16) * 0.5
    pt_b = torch.randn(1, E, K, N, dtype=torch.bfloat16) * 0.2

    weight_mem_cfg = prefetch.weight_memory_config_for_load(device, (1, E, K, N), ttnn.bfloat16, grouped=True)
    tt_a = ttnn.from_torch(
        pt_a, device=device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    tt_b = ttnn.from_torch(
        pt_b, device=device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, memory_config=weight_mem_cfg
    )
    tt_b = prefetch._as_grouped_weight(tt_b)

    nodes = prefetch.num_prefetch_nodes(device)
    per_core_n = (N // 32) // nodes
    program_config = ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
        compute_with_storage_grid_size=ttnn.CoreCoord(nodes, 1),
        in0_block_w=2,
        out_subblock_h=1,
        out_subblock_w=1,
        out_block_h=1,
        out_block_w=per_core_n,
        per_core_M=1,
        per_core_N=per_core_n,
        fuse_batch=False,
        fused_activation=None,
        mcast_in0=True,
    )
    return E, M, K, N, pt_a.float(), pt_b.float(), tt_a, tt_b, program_config


@pytest.mark.skipif(not is_quasar(), reason="Quasar zero-sync prefetcher test requires Quasar")
@pytest.mark.parametrize("nnz_given", [False, True], ids=["nnz_none", "nnz_given"])
@parametrize_mesh_with_fabric([(1, 1)])
def test_quasar_zero_sync_sparse_matmul_eager_no_host_sync(mesh_device, monkeypatch, nnz_given):
    """prefetch.sparse_matmul runs eagerly with dynamic device-written masks and zero host syncs."""
    monkeypatch.setenv("PREFETCH_WITH_SPARSE_MATMUL", "1")
    monkeypatch.setenv("GPT_OSS_PREFETCH_ZERO_SYNC", "1")
    monkeypatch.setenv("GPT_OSS_PREFETCH_MASK_SLOTS", "8")
    _require_zero_sync_prefetcher(mesh_device)

    E, M, K, N, pt_a, pt_b, tt_a, tt_b, program_config = _setup_sparse_case(mesh_device)
    selections = [(0, 2), (1, 5), (3, 7)]
    mask_buf = ttnn.from_torch(
        _mask_tensor(E, ()),
        device=mesh_device,
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    l1_sources = [
        ttnn.from_torch(
            _mask_tensor(E, active),
            device=mesh_device,
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            memory_config=ttnn.L1_MEMORY_CONFIG,
        )
        for active in selections
    ]

    orig_sync = ttnn.synchronize_device

    def _forbid_sync(*args, **kwargs):
        raise AssertionError("ttnn.synchronize_device must not be called inside zero-sync prefetch.sparse_matmul")

    try:
        for step, (src, active) in enumerate(zip(l1_sources, selections)):
            ttnn.copy(src, mask_buf)
            nnz = len(active) if nnz_given else None
            with monkeypatch.context() as mp:
                mp.setattr(ttnn, "synchronize_device", _forbid_sync)
                tt_out = prefetch.sparse_matmul(
                    tt_a,
                    tt_b,
                    sparsity=mask_buf,
                    nnz=nnz,
                    program_config=program_config,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    dtype=ttnn.bfloat16,
                )
            got = ttnn.to_torch(ttnn.get_device_tensors(tt_out)[0]).float().reshape(E, M, N)
            for e in range(E):
                if e in active:
                    expected = pt_a[0, 0] @ pt_b[0, e]
                    pcc = _pcc(got[e], expected)
                    logger.info(f"[zero_sync_eager] step={step} nnz_given={nnz_given} e={e}: pcc={pcc:.6f}")
                    assert pcc >= 0.9999, f"step {step} expert {e} PCC {pcc:.6f} < 0.9999"
                else:
                    assert torch.count_nonzero(got[e]) == 0, f"step {step} masked expert {e} not zero"
    finally:
        monkeypatch.setattr(ttnn, "synchronize_device", orig_sync)
        prefetch.stop(mesh_device)


@pytest.mark.skipif(not is_quasar(), reason="Quasar traced zero-sync prefetcher test requires Quasar")
@pytest.mark.parametrize(
    "mesh_device, device_params",
    [pytest.param((1, 1), {"trace_region_size": 4 << 20}, id="1x1")],
    indirect=True,
)
def test_quasar_zero_sync_sparse_matmul_in_trace(mesh_device, device_params, monkeypatch):
    """Capture prefetch.sparse_matmul inside a Metal Trace and replay with changing expert masks."""
    monkeypatch.setenv("PREFETCH_WITH_SPARSE_MATMUL", "1")
    monkeypatch.setenv("GPT_OSS_PREFETCH_ZERO_SYNC", "1")
    monkeypatch.setenv("GPT_OSS_PREFETCH_MASK_SLOTS", "8")
    _require_zero_sync_prefetcher(mesh_device)

    E, M, K, N, pt_a, pt_b, tt_a, tt_b, program_config = _setup_sparse_case(mesh_device)
    selections = [(0, 2), (1, 5), (3, 7)]
    mask_src = ttnn.from_torch(
        _mask_tensor(E, selections[0]),
        device=mesh_device,
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )

    def _forbid_sync(*args, **kwargs):
        raise AssertionError("ttnn.synchronize_device must not be called inside zero-sync prefetch.sparse_matmul")

    def _call():
        return prefetch.sparse_matmul(
            tt_a,
            tt_b,
            sparsity=mask_src,
            nnz=None,
            program_config=program_config,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            dtype=ttnn.bfloat16,
        )

    trace_id = None
    try:
        # 1. Eager warmup (compiles programs and allocates persistent mask ring before trace capture)
        with monkeypatch.context() as mp:
            mp.setattr(ttnn, "synchronize_device", _forbid_sync)
            eager_out = _call()
        eager_pt = ttnn.to_torch(ttnn.get_device_tensors(eager_out)[0]).float().reshape(E, M, N)
        for e in selections[0]:
            assert _pcc(eager_pt[e], pt_a[0, 0] @ pt_b[0, e]) >= 0.9999

        # 2. Capture into Metal Trace with zero host syncs
        trace_id = ttnn.begin_trace_capture(mesh_device, cq_id=0)
        with monkeypatch.context() as mp:
            mp.setattr(ttnn, "synchronize_device", _forbid_sync)
            traced_out = _call()
        ttnn.end_trace_capture(mesh_device, trace_id, cq_id=0)

        # 3. Replay trace across distinct expert selections and verify exact parity vs golden + eager
        for replay_idx, active in enumerate(selections):
            host_mask = ttnn.from_torch(_mask_tensor(E, active), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)
            ttnn.copy_host_to_device_tensor(host_mask, mask_src)
            ttnn.execute_trace(mesh_device, trace_id, cq_id=0, blocking=True)
            got = ttnn.to_torch(ttnn.get_device_tensors(traced_out)[0]).float().reshape(E, M, N)
            for e in range(E):
                if e in active:
                    expected = pt_a[0, 0] @ pt_b[0, e]
                    pcc = _pcc(got[e], expected)
                    logger.info(f"[zero_sync_trace] replay={replay_idx} e={e}: pcc={pcc:.6f}")
                    assert pcc >= 0.9999, f"replay {replay_idx} expert {e} PCC {pcc:.6f} < 0.9999"
                else:
                    assert torch.count_nonzero(got[e]) == 0, f"replay {replay_idx} masked expert {e} not zero"
            if replay_idx == 0:
                traced_vs_eager = _pcc(got, eager_pt)
                logger.info(f"[zero_sync_trace] traced vs eager PCC={traced_vs_eager:.6f}")
                assert traced_vs_eager >= 0.9999
    finally:
        if trace_id is not None:
            ttnn.release_trace(mesh_device, trace_id)
        prefetch.stop(mesh_device)


def _multi_group_mask_tensor(E: int, group_selections: tuple[tuple[int, ...], ...]) -> torch.Tensor:
    m = torch.zeros(1, 1, len(group_selections), E, dtype=torch.bfloat16)
    for g, active in enumerate(group_selections):
        m[0, 0, g, list(active)] = 1.0
    return m


@pytest.mark.skipif(not is_quasar(), reason="Quasar multi-group traced zero-sync prefetcher test requires Quasar")
@pytest.mark.parametrize(
    "mesh_device, device_params",
    [pytest.param((1, 1), {"trace_region_size": 8 << 20}, id="1x1")],
    indirect=True,
)
def test_quasar_zero_sync_sparse_matmul_multi_group_in_trace(mesh_device, device_params, monkeypatch):
    """Exercise multi-group (prefill gate/up) zero-sync mask staging eagerly and inside Metal Trace replays."""
    monkeypatch.setenv("PREFETCH_WITH_SPARSE_MATMUL", "1")
    monkeypatch.setenv("GPT_OSS_PREFETCH_ZERO_SYNC", "1")
    monkeypatch.setenv("GPT_OSS_PREFETCH_MASK_SLOTS", "8")
    _require_zero_sync_prefetcher(mesh_device)

    groups = 2
    E, M, K, N = 8, 32, 64, 64
    torch.manual_seed(202)
    pt_a = torch.randn(1, groups, M, K, dtype=torch.bfloat16) * 0.5
    pt_b = torch.randn(1, E, K, N, dtype=torch.bfloat16) * 0.2
    weight_mem_cfg = prefetch.weight_memory_config_for_load(mesh_device, (1, E, K, N), ttnn.bfloat16, grouped=True)
    tt_a = ttnn.from_torch(
        pt_a, device=mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    tt_b = ttnn.from_torch(
        pt_b, device=mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, memory_config=weight_mem_cfg
    )
    tt_b = prefetch._as_grouped_weight(tt_b)

    nodes = prefetch.num_prefetch_nodes(mesh_device)
    per_core_n = (N // 32) // nodes
    program_config = ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
        compute_with_storage_grid_size=ttnn.CoreCoord(nodes, 1),
        in0_block_w=2,
        out_subblock_h=1,
        out_subblock_w=1,
        out_block_h=1,
        out_block_w=per_core_n,
        per_core_M=1,
        per_core_N=per_core_n,
        fuse_batch=False,
        fused_activation=None,
        mcast_in0=True,
    )

    step_selections = [
        ((0, 2), (1, 5)),
        ((3, 6), (0, 7)),
        ((1, 4), (2, 3)),
    ]
    mask_src = ttnn.from_torch(
        _multi_group_mask_tensor(E, step_selections[0]),
        device=mesh_device,
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )

    def _forbid_sync(*args, **kwargs):
        raise AssertionError("ttnn.synchronize_device must not be called in multi-group zero-sync sparse_matmul")

    def _call():
        return prefetch.sparse_matmul(
            tt_a,
            tt_b,
            sparsity=mask_src,
            nnz=None,
            program_config=program_config,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            dtype=ttnn.bfloat16,
        )

    pt_a_f = pt_a.float()
    pt_b_f = pt_b.float()
    trace_id = None
    try:
        # 1. Eager warmup (compiles per-group slice/copy/sparse_matmul/concat and allocates mask ring).
        with monkeypatch.context() as mp:
            mp.setattr(ttnn, "synchronize_device", _forbid_sync)
            eager_out = _call()
        eager_pt = ttnn.to_torch(ttnn.get_device_tensors(eager_out)[0]).float().reshape(groups, E, M, N)
        for g, active in enumerate(step_selections[0]):
            for e in range(E):
                if e in active:
                    assert _pcc(eager_pt[g, e], pt_a_f[0, g] @ pt_b_f[0, e]) >= 0.9999
                else:
                    assert torch.count_nonzero(eager_pt[g, e]) == 0

        # 2. Capture multi-group sparse_matmul into Metal Trace with zero host syncs.
        trace_id = ttnn.begin_trace_capture(mesh_device, cq_id=0)
        with monkeypatch.context() as mp:
            mp.setattr(ttnn, "synchronize_device", _forbid_sync)
            traced_out = _call()
        ttnn.end_trace_capture(mesh_device, trace_id, cq_id=0)

        # 3. Replay across distinct per-group mask combinations and check exact parity vs golden + eager.
        for replay_idx, group_sel in enumerate(step_selections):
            host_mask = ttnn.from_torch(
                _multi_group_mask_tensor(E, group_sel), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT
            )
            ttnn.copy_host_to_device_tensor(host_mask, mask_src)
            ttnn.execute_trace(mesh_device, trace_id, cq_id=0, blocking=True)
            got = ttnn.to_torch(ttnn.get_device_tensors(traced_out)[0]).float().reshape(groups, E, M, N)
            for g, active in enumerate(group_sel):
                for e in range(E):
                    if e in active:
                        expected = pt_a_f[0, g] @ pt_b_f[0, e]
                        pcc = _pcc(got[g, e], expected)
                        logger.info(f"[zero_sync_multi_group_trace] replay={replay_idx} g={g} e={e}: pcc={pcc:.6f}")
                        assert pcc >= 0.9999, f"replay {replay_idx} group {g} expert {e} PCC {pcc:.6f} < 0.9999"
                    else:
                        assert torch.count_nonzero(got[g, e]) == 0, f"replay {replay_idx} g={g} e={e} not zero"
            if replay_idx == 0:
                traced_vs_eager = _pcc(got, eager_pt)
                logger.info(f"[zero_sync_multi_group_trace] traced vs eager PCC={traced_vs_eager:.6f}")
                assert traced_vs_eager >= 0.9999
    finally:
        if trace_id is not None:
            ttnn.release_trace(mesh_device, trace_id)
        prefetch.stop(mesh_device)


def _reference_mlp_decode(x_pt, state_dict, k, swiglu_limit=7.0, alpha=1.702):
    """Exact PyTorch golden reference for GPT-OSS B=1 MoE MLP decode."""
    x = x_pt.reshape(1, -1).float()
    logits = x @ state_dict["router.weight"].float().T + state_dict["router.bias"].float()
    top_vals, top_ids = torch.topk(logits, k=k, dim=-1, sorted=True)
    weights = torch.softmax(top_vals, dim=-1)[0]

    gate_w = state_dict["experts.gate_up_proj"][..., ::2].float()
    up_w = state_dict["experts.gate_up_proj"][..., 1::2].float()
    gate_b = state_dict["experts.gate_up_proj_bias"][..., ::2].float()
    up_b = state_dict["experts.gate_up_proj_bias"][..., 1::2].float()
    down_w = state_dict["experts.down_proj"].float()
    down_b = state_dict["experts.down_proj_bias"].float()

    acc = torch.zeros_like(x)
    for i in range(k):
        e = int(top_ids[0, i].item())
        g = (x @ gate_w[e] + gate_b[e]).clamp(max=swiglu_limit)
        u = (x @ up_w[e] + up_b[e]).clamp(min=-swiglu_limit, max=swiglu_limit)
        h = g * torch.sigmoid(alpha * g) * (u + 1.0)
        d = h @ down_w[e] + down_b[e]
        acc = acc + weights[i] * d
    return acc.reshape(1, 1, 1, -1)


def _make_tiny_mlp(mesh_device, *, E=32, k=4, H=128, I=64):
    from types import SimpleNamespace

    from models.experimental.ops.quasar.gpt_oss.config import MeshConfig, ModeConfig
    from models.experimental.ops.quasar.gpt_oss.tt.mlp import MLP

    torch.manual_seed(17)
    hf_config = SimpleNamespace(
        hidden_size=H,
        intermediate_size=I,
        num_local_experts=E,
        num_experts_per_tok=k,
        swiglu_limit=7.0,
    )
    state_dict = {
        "router.weight": torch.randn(E, H) * 0.2,
        "router.bias": torch.randn(E) * 0.05,
        "experts.gate_up_proj": torch.randn(E, H, 2 * I) * 0.1,
        "experts.gate_up_proj_bias": torch.randn(E, 2 * I) * 0.05,
        "experts.down_proj": torch.randn(E, I, H) * 0.1,
        "experts.down_proj_bias": torch.randn(E, H) * 0.05,
    }
    mesh_config = MeshConfig(
        tuple(mesh_device.shape), decode=ModeConfig(tp=1, ep=1), prefill=ModeConfig(tp=1, ep=1, sp=1)
    )
    mlp = MLP(
        mesh_device=mesh_device,
        hf_config=hf_config,
        state_dict=state_dict,
        ccl_manager=None,
        mesh_config=mesh_config,
        use_throughput_experts=False,
    )
    return mlp, state_dict


@pytest.mark.skipif(not is_quasar(), reason="Quasar indexed decode test requires Quasar")
@pytest.mark.parametrize("mesh_device", [(1, 1)], indirect=True)
def test_quasar_indexed_decode_topk_signal_eager(mesh_device, monkeypatch):
    """W4.1b eager: topk(prefetcher_signal_id=0) + INDEX_LIST MLP decode matches mask mode & golden."""
    monkeypatch.setenv("PREFETCH_WITH_SPARSE_MATMUL", "1")
    monkeypatch.setenv("GPT_OSS_PREFETCH_ZERO_SYNC", "1")
    monkeypatch.setenv("GPT_OSS_PREFETCH_INDEXED_DECODE", "1")
    _require_zero_sync_prefetcher(mesh_device)

    E, k, H, I = 32, 4, 128, 64
    mlp, state_dict = _make_tiny_mlp(mesh_device, E=E, k=k, H=H, I=I)

    def _forbid(name):
        def _fn(*args, **kwargs):
            raise AssertionError(f"{name} must not be called in W4.1b indexed decode")

        return _fn

    torch.manual_seed(42)
    tokens_pt = [torch.randn(1, 1, 1, H, dtype=torch.float32) * 0.5 for _ in range(3)]
    try:
        for step, x_pt in enumerate(tokens_pt):
            golden = _reference_mlp_decode(x_pt, state_dict, k=k)

            # 1. Indexed decode: zero synchronize_device, zero copy, zero signal_tensor_prefetcher, zero scatter.
            monkeypatch.setenv("GPT_OSS_PREFETCH_INDEXED_DECODE", "1")
            x_idx = ttnn.from_torch(
                x_pt.to(torch.bfloat16), device=mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT
            )
            with monkeypatch.context() as mp:
                mp.setattr(ttnn, "synchronize_device", _forbid("synchronize_device"))
                mp.setattr(ttnn, "copy", _forbid("copy"))
                mp.setattr(ttnn, "scatter", _forbid("scatter"))
                mp.setattr(ttnn.experimental, "signal_tensor_prefetcher", _forbid("signal_tensor_prefetcher"))
                out_idx = mlp(x_idx, is_decode=True)
            got_idx = ttnn.to_torch(ttnn.get_device_tensors(out_idx)[0]).float()

            # 2. Mask-mode W4.1a baseline on the exact same MLP & weights.
            monkeypatch.setenv("GPT_OSS_PREFETCH_INDEXED_DECODE", "0")
            x_msk = ttnn.from_torch(
                x_pt.to(torch.bfloat16), device=mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT
            )
            out_msk = mlp(x_msk, is_decode=True)
            got_msk = ttnn.to_torch(ttnn.get_device_tensors(out_msk)[0]).float()

            pcc_golden = _pcc(got_idx, golden)
            pcc_vs_mask = _pcc(got_idx, got_msk)
            logger.info(
                f"[w41b_indexed_eager] step={step}: pcc_vs_golden={pcc_golden:.6f} pcc_vs_mask={pcc_vs_mask:.6f}"
            )
            assert torch.isfinite(got_idx).all(), f"step {step} non-finite indexed decode output"
            assert pcc_golden >= 0.995, f"step {step} indexed vs golden PCC {pcc_golden:.6f} < 0.995"
            assert pcc_vs_mask >= 0.9999, f"step {step} indexed vs mask PCC {pcc_vs_mask:.6f} < 0.9999"
    finally:
        prefetch.stop(mesh_device)


@pytest.mark.skipif(not is_quasar(), reason="Quasar traced indexed decode test requires Quasar")
@pytest.mark.parametrize(
    "mesh_device, device_params",
    [pytest.param((1, 1), {"trace_region_size": 8 << 20}, id="1x1")],
    indirect=True,
)
def test_quasar_indexed_decode_topk_signal_in_trace(mesh_device, device_params, monkeypatch):
    """W4.1b trace: capture full MLP decode (topk signal + INDEX_LIST pipes + embedding bias) and replay 3 tokens."""
    monkeypatch.setenv("PREFETCH_WITH_SPARSE_MATMUL", "1")
    monkeypatch.setenv("GPT_OSS_PREFETCH_ZERO_SYNC", "1")
    monkeypatch.setenv("GPT_OSS_PREFETCH_INDEXED_DECODE", "1")
    _require_zero_sync_prefetcher(mesh_device)

    E, k, H, I = 32, 4, 128, 64
    mlp, state_dict = _make_tiny_mlp(mesh_device, E=E, k=k, H=H, I=I)

    def _forbid(name):
        def _fn(*args, **kwargs):
            raise AssertionError(f"{name} must not be called in traced W4.1b indexed decode")

        return _fn

    torch.manual_seed(99)
    tokens_pt = [torch.randn(1, 1, 1, H, dtype=torch.float32) * 0.5 for _ in range(3)]
    x_src = ttnn.from_torch(
        tokens_pt[0].to(torch.bfloat16),
        device=mesh_device,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )

    def _run_step():
        # Produce a fresh trace-local buffer because decode_forward deallocates hidden_states after up_proj.
        x_in = ttnn.add(x_src, 0.0)
        return mlp(x_in, is_decode=True)

    trace_id = None
    try:
        # 1. Eager warmup to compile all programs before trace capture.
        with monkeypatch.context() as mp:
            mp.setattr(ttnn, "synchronize_device", _forbid("synchronize_device"))
            mp.setattr(ttnn, "copy", _forbid("copy"))
            mp.setattr(ttnn, "scatter", _forbid("scatter"))
            mp.setattr(ttnn.experimental, "signal_tensor_prefetcher", _forbid("signal_tensor_prefetcher"))
            eager_out = _run_step()
        eager_pt = ttnn.to_torch(ttnn.get_device_tensors(eager_out)[0]).float()
        assert _pcc(eager_pt, _reference_mlp_decode(tokens_pt[0], state_dict, k=k)) >= 0.995

        # 2. Capture full MLP decode into Metal Trace.
        trace_id = ttnn.begin_trace_capture(mesh_device, cq_id=0)
        with monkeypatch.context() as mp:
            mp.setattr(ttnn, "synchronize_device", _forbid("synchronize_device"))
            mp.setattr(ttnn, "copy", _forbid("copy"))
            mp.setattr(ttnn, "scatter", _forbid("scatter"))
            mp.setattr(ttnn.experimental, "signal_tensor_prefetcher", _forbid("signal_tensor_prefetcher"))
            traced_out = _run_step()
        ttnn.end_trace_capture(mesh_device, trace_id, cq_id=0)

        # 3. Replay trace across 3 distinct tokens (selecting different top-k experts on every replay).
        for step, x_pt in enumerate(tokens_pt):
            host_x = ttnn.from_torch(x_pt.to(torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
            ttnn.copy_host_to_device_tensor(host_x, x_src)
            ttnn.execute_trace(mesh_device, trace_id, cq_id=0, blocking=True)
            got = ttnn.to_torch(ttnn.get_device_tensors(traced_out)[0]).float()
            golden = _reference_mlp_decode(x_pt, state_dict, k=k)
            pcc_golden = _pcc(got, golden)
            logger.info(f"[w41b_indexed_trace] replay={step}: pcc_vs_golden={pcc_golden:.6f}")
            assert torch.isfinite(got).all(), f"replay {step} non-finite traced output"
            assert pcc_golden >= 0.995, f"replay {step} traced vs golden PCC {pcc_golden:.6f} < 0.995"
            if step == 0:
                traced_vs_eager = _pcc(got, eager_pt)
                logger.info(f"[w41b_indexed_trace] traced vs eager PCC={traced_vs_eager:.6f}")
                assert traced_vs_eager >= 0.9999
    finally:
        if trace_id is not None:
            ttnn.release_trace(mesh_device, trace_id)
        prefetch.stop(mesh_device)
