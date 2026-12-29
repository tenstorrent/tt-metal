# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Screen GPT-OSS-120B expert matmul shapes with native Quasar MXFP4 (and MXFP8 over prefetcher).

GPT-OSS-120B expert dimensions (hidden=2880, intermediate=2880, 128 experts):
  - TP=1 (1-Module):  gate/up/down -> K=2880, N=2880 (90 tiles)
  - TP=8 (8-Module):  gate/up      -> K=2880, N=384  (360 padded to 12 tiles)
                      down         -> K=384,  N=2880 (360 padded to 12 tiles; MX requires K % 32 == 0)

Each shape is compared against a PyTorch simulated MXFP4 golden (same host quantization round-trip
that ``ttnn.from_torch(..., dtype=ttnn.mxfp4)`` produces) at PCC >= 0.995 with zero NaN/Inf to
isolate Quasar MXFP4 kernel/LLK bugs from quantization error.

Note: On Quasar ``ttnn.experimental.quasar.matmul``, MXFP4 uses the 2x-packed SrcB path
(``MxFp4_2x_B``), which requires both operands to be ``ttnn.mxfp4``.

Run on Quasar ttsim:
    ARCH_NAME=quasar pytest -svv models/experimental/ops/quasar/tests/gpt_oss_ops/test_mxfp4_expert_shapes.py
"""

import pytest
import torch
from loguru import logger

import ttnn
from models.common.utility_functions import is_quasar
from models.experimental.ops.quasar.gpt_oss.tt import prefetch
from models.experimental.ops.quasar.gpt_oss.utils.general_utils import get_compute_grid_size
from models.experimental.ops.quasar.tests.gpt_oss_ops import graph_case as G

qsr = ttnn.experimental.quasar

_PCC_THRESHOLD = 0.995


@pytest.fixture
def prefetch_cleanup():
    yield
    prefetch.stop()


def _require_quasar_mx(device):
    if not is_quasar() or device.arch() != ttnn.device.Arch.QUASAR:
        pytest.skip("MXFP4 expert matmul screen requires Quasar")
    if not hasattr(ttnn, "mxfp4"):
        pytest.skip("ttnn.mxfp4 is not available in this build")


def _mx_round_trip(x: torch.Tensor, dtype) -> torch.Tensor:
    """Host MX quantization round-trip matching what ttnn.from_torch places on device."""
    if dtype == ttnn.bfloat16:
        return x.to(torch.bfloat16).to(torch.float32)
    return ttnn.to_torch(ttnn.from_torch(x.to(torch.float32), dtype=dtype, layout=ttnn.TILE_LAYOUT)).to(torch.float32)


def _to_device(device, x: torch.Tensor, dtype):
    src = x.to(torch.bfloat16) if dtype == ttnn.bfloat16 else x.to(torch.float32)
    return ttnn.from_torch(
        src,
        device=device,
        dtype=dtype,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


def _lofi_compute_config(device):
    return ttnn.init_device_compute_kernel_config(
        device.arch(),
        math_fidelity=ttnn.MathFidelity.LoFi,
        math_approx_mode=False,
        fp32_dest_acc_en=False,
        packer_l1_acc=True,
    )


def _pcc(got: torch.Tensor, expected: torch.Tensor) -> float:
    a = got.float().reshape(-1).double()
    b = expected.float().reshape(-1).double()
    a = a - a.mean()
    b = b - b.mean()
    denom = torch.linalg.vector_norm(a) * torch.linalg.vector_norm(b)
    if float(denom) == 0.0:
        return 1.0 if torch.allclose(a, b) else 0.0
    return float(torch.dot(a, b) / denom)


def _check_mx_output(got: torch.Tensor, expected: torch.Tensor, label: str, pcc_threshold: float = _PCC_THRESHOLD):
    assert got.shape == expected.shape, f"{label}: shape mismatch {tuple(got.shape)} vs {tuple(expected.shape)}"
    got_f = got.float()
    assert torch.isfinite(got_f).all(), f"{label}: non-finite values in device output"
    pcc = _pcc(got_f, expected.float())
    logger.info(f"[MX screen] {label}: PCC={pcc:.6f} (threshold={pcc_threshold})")
    assert pcc >= pcc_threshold, f"{label}: PCC={pcc:.6f} < {pcc_threshold}"


# All GPT-OSS-120B expert matmul shapes: (M, K, N)
_EXPERT_SHAPES = [
    pytest.param(32, 2880, 384, id="decode_b1_tp8_gate_up"),
    pytest.param(32, 384, 2880, id="decode_b1_tp8_down"),
    pytest.param(128, 2880, 384, id="decode_b4_tp8_gate_up"),
    pytest.param(128, 384, 2880, id="decode_b4_tp8_down"),
    pytest.param(32, 2880, 2880, id="decode_b1_tp1_expert"),
    pytest.param(128, 2880, 2880, id="decode_b4_tp1_expert"),
    pytest.param(1024, 2880, 384, id="prefill_1k_tp8_gate_up"),
    pytest.param(1024, 384, 2880, id="prefill_1k_tp8_down"),
]


@pytest.mark.skipif(not is_quasar(), reason="MXFP4 expert matmul screen requires Quasar")
@G.with_default_mesh()
@pytest.mark.parametrize("M, K, N", _EXPERT_SHAPES)
@pytest.mark.parametrize("out_dtype", ["bfloat16", "mxfp8_e4m3"], ids=["out_bf16", "out_mxfp8"])
@pytest.mark.parametrize("with_bias", [False, True], ids=["no_bias", "with_bias"])
def test_mxfp4_120b_expert_matmul_shapes(ttnn_mesh_device, M, K, N, out_dtype, with_bias):
    """Screen GPT-OSS-120B expert shapes with ttnn.mxfp4 x ttnn.mxfp4 at LoFi vs simulated MXFP4 golden."""
    _require_quasar_mx(ttnn_mesh_device)
    resolved_out_dtype = getattr(ttnn, out_dtype)

    torch.manual_seed(42)
    pt_a = torch.randn(1, 1, M, K) * 0.5
    pt_b = torch.randn(1, 1, K, N) * 0.02
    qa = _mx_round_trip(pt_a, ttnn.mxfp4)
    qb = _mx_round_trip(pt_b, ttnn.mxfp4)
    golden = qa @ qb

    tt_a = _to_device(ttnn_mesh_device, pt_a, ttnn.mxfp4)
    tt_b = _to_device(ttnn_mesh_device, pt_b, ttnn.mxfp4)
    compute_cfg = _lofi_compute_config(ttnn_mesh_device)

    if with_bias:
        pt_bias = torch.randn(1, 1, 1, N) * 0.02
        tt_bias = _to_device(ttnn_mesh_device, pt_bias, ttnn.bfloat16)
        golden = golden + pt_bias.to(torch.bfloat16).to(torch.float32)
        tt_out = qsr.linear(
            tt_a,
            tt_b,
            bias=tt_bias,
            dtype=resolved_out_dtype,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            compute_kernel_config=compute_cfg,
        )
    else:
        tt_out = qsr.matmul(
            tt_a,
            tt_b,
            dtype=resolved_out_dtype,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            compute_kernel_config=compute_cfg,
        )

    assert tt_out.dtype == resolved_out_dtype
    expected = _mx_round_trip(golden, resolved_out_dtype)
    got = ttnn.to_torch(tt_out)
    label = f"mxfp4 [{M}x{K}]x[{K}x{N}] out={out_dtype} bias={with_bias}"
    _check_mx_output(got, expected, label, pcc_threshold=_PCC_THRESHOLD)


@pytest.mark.skipif(not is_quasar(), reason="MXFP4 prefetcher screen requires Quasar")
@G.with_default_mesh()
@pytest.mark.parametrize(
    "M, K, N",
    [
        pytest.param(32, 2880, 384, id="decode_b1_tp8_gate_up"),
        pytest.param(32, 384, 2880, id="decode_b1_tp8_down"),
    ],
)
@pytest.mark.parametrize("mx_dtype", ["mxfp4", "mxfp8_e4m3"], ids=["mxfp4", "mxfp8"])
def test_mxfp4_120b_tp8_with_prefetcher(ttnn_mesh_device, monkeypatch, prefetch_cleanup, M, K, N, mx_dtype):
    """Screen GPT-OSS-120B TP=8 MXFP4 and MXFP8 expert shapes streamed over the Quasar tensor prefetcher."""
    _require_quasar_mx(ttnn_mesh_device)
    if not ttnn.experimental.is_tensor_prefetcher_supported(ttnn_mesh_device):
        pytest.skip("tensor prefetcher is not available on this device")
    nodes = prefetch.num_prefetch_nodes(ttnn_mesh_device)
    grid = get_compute_grid_size(ttnn_mesh_device)
    if grid.x * grid.y < nodes:
        pytest.skip(f"prefetch needs {nodes} compute nodes; grid is {grid.x}x{grid.y}")

    dtype = getattr(ttnn, mx_dtype)
    monkeypatch.setenv("PREFETCH_WITH_EXPERIMENTAL_MATMUL", "1")
    torch.manual_seed(7)
    pt_a = torch.randn(1, 1, M, K) * 0.5
    pt_b = torch.randn(K, N) * 0.02
    qa = _mx_round_trip(pt_a, dtype)
    qb = _mx_round_trip(pt_b, dtype)
    expected = _mx_round_trip(qa[0, 0] @ qb, ttnn.bfloat16)

    tt_a = _to_device(ttnn_mesh_device, pt_a, dtype)
    tt_b = _to_device(ttnn_mesh_device, pt_b, dtype)
    tt_out = prefetch.experimental_matmul(
        tt_a,
        tt_b,
        dtype=ttnn.bfloat16,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        compute_kernel_config=_lofi_compute_config(ttnn_mesh_device),
    )

    session = prefetch._sessions.get(id(ttnn_mesh_device))
    assert (
        session is not None and session.started and session.pipes is not None
    ), "Expected tensor prefetcher session and pipes to be active for MX matmul"

    got = ttnn.to_torch(tt_out).reshape(M, N)
    _check_mx_output(got, expected, f"{mx_dtype}_prefetch [{M}x{K}]x[{K}x{N}]", pcc_threshold=_PCC_THRESHOLD)


@pytest.mark.skipif(not is_quasar(), reason="MXFP4 native cache test requires Quasar")
@G.with_default_mesh()
def test_mxfp4_native_nd_shard_cache_skips_relayout(ttnn_mesh_device, monkeypatch, prefetch_cleanup, tmp_path):
    """Caching receiver-contiguous NdShardSpec MXFP4 weights in TT_CACHE_PATH skips _relayout()."""
    _require_quasar_mx(ttnn_mesh_device)
    if not ttnn.experimental.is_tensor_prefetcher_supported(ttnn_mesh_device):
        pytest.skip("tensor prefetcher is not available on this device")
    nodes = prefetch.num_prefetch_nodes(ttnn_mesh_device)
    grid = get_compute_grid_size(ttnn_mesh_device)
    if grid.x * grid.y < nodes:
        pytest.skip(f"prefetch needs {nodes} compute nodes; grid is {grid.x}x{grid.y}")

    monkeypatch.setenv("PREFETCH_WITH_EXPERIMENTAL_MATMUL", "1")
    M, K, N = 32, 2880, 384
    torch.manual_seed(11)
    pt_a = torch.randn(1, 1, M, K) * 0.5
    pt_b = torch.randn(K, N) * 0.02
    expected = _mx_round_trip(_mx_round_trip(pt_a, ttnn.mxfp4)[0, 0] @ _mx_round_trip(pt_b, ttnn.mxfp4), ttnn.bfloat16)

    mem_cfg = prefetch.weight_memory_config_for_load(ttnn_mesh_device, (K, N), ttnn.mxfp4, grouped=False)
    assert mem_cfg.nd_shard_spec is not None
    cache_prefix = str(tmp_path / "tp8_gate_up_mxfp4")

    # Cold cache generation directly into receiver-contiguous NdShardSpec layout.
    cold_b = ttnn.as_tensor(
        pt_b.to(torch.float32),
        device=ttnn_mesh_device,
        dtype=ttnn.mxfp4,
        layout=ttnn.TILE_LAYOUT,
        memory_config=mem_cfg,
        cache_file_name=cache_prefix,
    )
    assert cold_b.memory_config().nd_shard_spec is not None
    cold_b.deallocate(True)

    # Warm reload from disk with host tensor=None; fail immediately if _relayout() or a
    # redundant on-device reshard (ttnn.to_memory_config) is triggered during cache load.
    def _forbid_relayout(*args, **kwargs):
        raise AssertionError("prefetch._relayout() must not run when weight is cached in NdShardSpec layout")

    def _forbid_to_memory_config(*args, **kwargs):
        raise AssertionError("ttnn.to_memory_config() must not run when reloading matching NdShardSpec cache")

    monkeypatch.setattr(prefetch, "_relayout", _forbid_relayout)

    with monkeypatch.context() as mp:
        mp.setattr(ttnn, "to_memory_config", _forbid_to_memory_config)
        warm_b = ttnn.as_tensor(
            None,
            device=ttnn_mesh_device,
            dtype=ttnn.mxfp4,
            layout=ttnn.TILE_LAYOUT,
            memory_config=mem_cfg,
            cache_file_name=cache_prefix,
        )
    assert warm_b.memory_config() == mem_cfg
    assert warm_b.memory_config().nd_shard_spec is not None
    prepared_b = prefetch.prepare_dense_weight(warm_b)
    assert prepared_b is warm_b

    tt_a = _to_device(ttnn_mesh_device, pt_a, ttnn.mxfp4)
    tt_out = prefetch.experimental_matmul(
        tt_a,
        prepared_b,
        dtype=ttnn.bfloat16,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        compute_kernel_config=_lofi_compute_config(ttnn_mesh_device),
    )
    got = ttnn.to_torch(tt_out).reshape(M, N)
    _check_mx_output(got, expected, "mxfp4_native_cache [32x2880]x[2880x384]", pcc_threshold=_PCC_THRESHOLD)


@pytest.mark.skipif(not is_quasar(), reason="MXFP4 sparse_matmul test requires Quasar")
@G.with_default_mesh()
@pytest.mark.parametrize(
    "K, N, is_input_a_sparse",
    [
        pytest.param(2880, 384, False, id="tp8_gate_up"),
        pytest.param(384, 2880, True, id="tp8_down"),
    ],
)
@pytest.mark.parametrize("use_prefetch", [False, True], ids=["direct", "prefetch"])
def test_mxfp4_sparse_matmul_experts(
    ttnn_mesh_device, monkeypatch, prefetch_cleanup, K, N, is_input_a_sparse, use_prefetch
):
    """Verify Quasar sparse_matmul with grouped MXFP4 expert weights (direct and over prefetcher pipes)."""
    _require_quasar_mx(ttnn_mesh_device)
    if use_prefetch:
        if not ttnn.experimental.is_tensor_prefetcher_supported(ttnn_mesh_device):
            pytest.skip("tensor prefetcher is not available on this device")
        nodes = prefetch.num_prefetch_nodes(ttnn_mesh_device)
        grid = get_compute_grid_size(ttnn_mesh_device)
        if grid.x * grid.y < nodes:
            pytest.skip(f"prefetch needs {nodes} compute nodes; grid is {grid.x}x{grid.y}")

    monkeypatch.setenv("PREFETCH_WITH_SPARSE_MATMUL", "1" if use_prefetch else "0")
    E, M = 4, 32
    active = (0, 2)
    torch.manual_seed(13)
    pt_a = torch.randn(1, E if is_input_a_sparse else 1, M, K) * 0.5
    pt_b = torch.randn(1, E, K, N) * 0.02
    qa = _mx_round_trip(pt_a, ttnn.mxfp4)
    qb = _mx_round_trip(pt_b, ttnn.mxfp4)

    mask = torch.zeros(1, 1, 1, E)
    mask[..., list(active)] = 1.0
    tt_sparsity = ttnn.from_torch(
        mask,
        device=ttnn_mesh_device,
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    tt_a = _to_device(ttnn_mesh_device, pt_a, ttnn.mxfp4)
    weight_mem_cfg = (
        prefetch.weight_memory_config_for_load(ttnn_mesh_device, (1, E, K, N), ttnn.mxfp4, grouped=True)
        if use_prefetch
        else ttnn.DRAM_MEMORY_CONFIG
    )
    tt_b = ttnn.from_torch(
        pt_b.to(torch.float32),
        device=ttnn_mesh_device,
        dtype=ttnn.mxfp4,
        layout=ttnn.TILE_LAYOUT,
        memory_config=weight_mem_cfg,
    )

    grid = get_compute_grid_size(ttnn_mesh_device)
    nodes = prefetch.num_prefetch_nodes(ttnn_mesh_device) if use_prefetch else min(2, int(grid.x))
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
    tt_out = prefetch.sparse_matmul(
        tt_a,
        tt_b,
        sparsity=tt_sparsity,
        nnz=None,
        is_input_a_sparse=is_input_a_sparse,
        program_config=program_config,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        dtype=ttnn.bfloat16,
        compute_kernel_config=_lofi_compute_config(ttnn_mesh_device),
    )

    got = ttnn.to_torch(tt_out).float().reshape(E, M, N)
    for e in range(E):
        if e in active:
            a_slice = qa[0, e] if is_input_a_sparse else qa[0, 0]
            expected = _mx_round_trip(a_slice @ qb[0, e], ttnn.bfloat16)
            _check_mx_output(
                got[e],
                expected,
                f"sparse_mxfp4_{'prefetch' if use_prefetch else 'direct'} e={e} [{M}x{K}]x[{K}x{N}]",
                pcc_threshold=_PCC_THRESHOLD,
            )
        else:
            assert torch.count_nonzero(got[e]) == 0, f"masked expert {e} was not zero"


@pytest.mark.skipif(not is_quasar(), reason="Mainline Metal 2.0 MX matmul test requires Quasar")
@G.with_default_mesh()
@pytest.mark.parametrize("factory_kind", ["1d_mcast_in1", "2d"])
def test_mainline_matmul_mxfp4_metal2_factories(ttnn_mesh_device, factory_kind):
    """Exercise mainline ttnn.matmul 1D mcast-in1 and 2D factories with MXFP4 inputs, MXFP8 output,
    packer_l1_acc=False, and multiple K blocks (unpadded Quasar MX L1 stride + Float16_b partials)."""
    _require_quasar_mx(ttnn_mesh_device)
    grid = get_compute_grid_size(ttnn_mesh_device)
    if grid.x < 2:
        pytest.skip(f"needs at least 2 cores in x; grid is {grid.x}x{grid.y}")

    torch.manual_seed(19)
    M, K, N = 64, 128, 64  # K=128 with in0_block_w=2 -> 2 K blocks (forces cross-block partials reload)
    pt_a = torch.randn(1, 1, M, K) * 0.5
    pt_b = torch.randn(1, 1, K, N) * 0.2
    qa = _mx_round_trip(pt_a, ttnn.mxfp4)[0, 0]
    qb = _mx_round_trip(pt_b, ttnn.mxfp4)[0, 0]
    expected = _mx_round_trip(qa @ qb, ttnn.mxfp8_e4m3)

    tt_a = _to_device(ttnn_mesh_device, pt_a, ttnn.mxfp4)
    tt_b = _to_device(ttnn_mesh_device, pt_b, ttnn.mxfp4)
    compute_cfg = ttnn.init_device_compute_kernel_config(
        ttnn_mesh_device.arch(),
        math_fidelity=ttnn.MathFidelity.LoFi,
        math_approx_mode=False,
        fp32_dest_acc_en=False,
        packer_l1_acc=False,
    )

    if factory_kind == "1d_mcast_in1":
        program_config = ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
            compute_with_storage_grid_size=ttnn.CoreCoord(2, 1),
            in0_block_w=2,
            out_subblock_h=1,
            out_subblock_w=1,
            out_block_h=1,
            out_block_w=2,
            per_core_M=1,
            per_core_N=2,
            fuse_batch=False,
            fused_activation=None,
            mcast_in0=False,
        )
    else:
        program_config = ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
            compute_with_storage_grid_size=ttnn.CoreCoord(2, 1),
            in0_block_w=2,
            out_subblock_h=1,
            out_subblock_w=1,
            out_block_h=2,
            out_block_w=1,
            per_core_M=2,
            per_core_N=1,
            transpose_mcast=False,
            fused_activation=None,
        )

    tt_out = ttnn.matmul(
        tt_a,
        tt_b,
        program_config=program_config,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        dtype=ttnn.mxfp8_e4m3,
        compute_kernel_config=compute_cfg,
    )
    got = ttnn.to_torch(tt_out).float().reshape(M, N)
    _check_mx_output(got, expected, f"mainline_matmul_{factory_kind}_mxfp4_out_mxfp8", pcc_threshold=_PCC_THRESHOLD)


@pytest.mark.skipif(not is_quasar(), reason="Sparse matmul MX-output partials test requires Quasar")
@G.with_default_mesh()
def test_mxfp4_sparse_matmul_mx_output_partials(ttnn_mesh_device):
    """Exercise sparse_matmul with MXFP4 inputs, MXFP8 output, packer_l1_acc=False, and 2 K blocks."""
    _require_quasar_mx(ttnn_mesh_device)
    grid = get_compute_grid_size(ttnn_mesh_device)
    nodes = min(2, int(grid.x))

    torch.manual_seed(23)
    E, M, K, N = 4, 32, 128, 64  # K=128 with in0_block_w=2 -> 2 K blocks
    active = (0, 2)
    pt_a = torch.randn(1, 1, M, K) * 0.5
    pt_b = torch.randn(1, E, K, N) * 0.2
    qa = _mx_round_trip(pt_a, ttnn.mxfp4)[0, 0]
    qb = _mx_round_trip(pt_b, ttnn.mxfp4)

    mask = torch.zeros(1, 1, 1, E)
    mask[..., list(active)] = 1.0
    tt_sparsity = ttnn.from_torch(
        mask,
        device=ttnn_mesh_device,
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    tt_a = _to_device(ttnn_mesh_device, pt_a, ttnn.mxfp4)
    tt_b = _to_device(ttnn_mesh_device, pt_b, ttnn.mxfp4)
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
    compute_cfg = ttnn.init_device_compute_kernel_config(
        ttnn_mesh_device.arch(),
        math_fidelity=ttnn.MathFidelity.LoFi,
        math_approx_mode=False,
        fp32_dest_acc_en=False,
        packer_l1_acc=False,
    )
    tt_out = ttnn.sparse_matmul(
        tt_a,
        tt_b,
        sparsity=tt_sparsity,
        nnz=None,
        program_config=program_config,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        dtype=ttnn.mxfp8_e4m3,
        compute_kernel_config=compute_cfg,
    )
    got = ttnn.to_torch(tt_out).float().reshape(E, M, N)
    for e in range(E):
        if e in active:
            expected = _mx_round_trip(qa @ qb[0, e], ttnn.mxfp8_e4m3)
            _check_mx_output(
                got[e],
                expected,
                f"sparse_mxfp4_out_mxfp8 e={e} [{M}x{K}]x[{K}x{N}]",
                pcc_threshold=_PCC_THRESHOLD,
            )
        else:
            assert torch.count_nonzero(got[e]) == 0, f"masked expert {e} was not zero"
