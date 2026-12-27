# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Matmuls over the Quasar dispatch-engine Tensor prefetcher's PrefetcherPipes: the unified matmul, and ttnn.sparse_matmul
with the MoE mask written on device as GPT-OSS does it.

The dispatch-engine prefetcher needs fast dispatch, so CI's slow-dispatch ttsim skips these. Run them on the Quasar
ttsim with quasar_32_arch.yaml as the sim's soc_descriptor.yaml and TT_METAL_DISABLE_FDS=1 (see
test_tensor_prefetcher_dispatch_engine.py), under an OS-level timeout: a request queued for a program that then
fails to build is never drained, and stopping the prefetcher waits for it.
"""

import pytest
import torch
import ttnn

from tests.ttnn.nightly.unit_tests.operations.experimental.quasar import test_matmul_unified_prefetcher as unified
from tests.ttnn.unit_tests.operations.prefetcher_common import (
    make_recv_contig_grouped_weight,
    tensor_prefetcher_session,
)
from tests.ttnn.unit_tests.operations.transformers import test_prefetcher_BH_tensor_large as bh
from tests.ttnn.utils_for_testing import assert_with_pcc
from tt_py_test_utils_common.utility_functions import is_quasar

qsr = ttnn._ttnn.operations.experimental.quasar
TILE = 32
SELECTIONS = [(0, 1, 6), (2, 3, 4), (1, 5, 7), (0, 1, 6)]
SIGNAL_ID = 1

needs_prefetcher = pytest.mark.skipif(not is_quasar(), reason="The dispatch-engine Tensor prefetcher runs on Quasar")


@pytest.fixture
def prefetcher(device):
    if not ttnn.experimental.is_tensor_prefetcher_supported(device):
        pytest.skip("Needs fast dispatch on a Quasar dispatch engine serving one command queue")


@needs_prefetcher
@pytest.mark.parametrize("weight_layout", ["recv_contig_contiguous", "recv_contig_strided"])
@pytest.mark.parametrize("K_chunk_tiles", [2, 4], ids=["K2", "K4"])
def test_unified_matmul(device, prefetcher, weight_layout, K_chunk_tiles):
    """Two receivers per DRAM bank, eight K tiles. Quasar DFBs have no block-float formats, so B is bfloat16."""
    N = device.dram_grid_size().x * 2 * 2 * TILE
    setup = unified._Setup(
        device, 8 * TILE, N, weight_layout, ttnn.bfloat16, pipe_entries=2, K_chunk_tiles=K_chunk_tiles
    )
    with tensor_prefetcher_session(device):
        for _ in range(2):
            out = setup.matmul(device, qsr.MatmulUnifiedProgramConfig(cores=setup.cores, K_chunk_tiles=K_chunk_tiles))
            unified._check(ttnn.to_torch(out), setup.golden)


@needs_prefetcher
def test_unified_matmul_auto_placement(device, prefetcher):
    N = device.dram_grid_size().x * 2 * 2 * TILE
    setup = unified._Setup(
        device, 8 * TILE, N, "recv_contig_contiguous", ttnn.bfloat16, pipe_entries=2, K_chunk_tiles=2
    )
    with tensor_prefetcher_session(device):
        unified._check(ttnn.to_torch(setup.matmul(device, None)), setup.golden)


def _sparse_setup(device, weight_layout="recv_contig_contiguous", recv_per_bank=2, in0_block_w=1):
    """An expert stack [1, E, K, N] over recv_per_bank receivers per DRAM bank (one N tile and K / in0_block_w K blocks
    each), its activation and program config, and pipes of four K blocks: bh._sparse_pipe_setup with those two knobs."""
    banks = device.dram_grid_size().x
    receivers = banks * recv_per_bank
    E, M, K, N = 8, TILE, 2 * receivers * TILE, receivers * TILE
    strategy = bh._SPARSE_WEIGHT_LAYOUTS[weight_layout]
    torch.manual_seed(0)
    pt_weight = torch.randn(1, E, K, N)
    pt_act = torch.randn(1, 1, M, K)
    setup = {
        "E": E,
        "M": M,
        "N": N,
        "pt_act": pt_act,
        "pt_weight": pt_weight,
        "is_input_a_sparse": False,
        "dtype": ttnn.bfloat16,
        "tt_act": ttnn.from_torch(
            pt_act, device=device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG
        ),
        "tt_weight": make_recv_contig_grouped_weight(
            device, pt_weight, banks, receivers, ttnn.bfloat16, distribution_strategy=strategy
        ),
        "program_config": ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
            compute_with_storage_grid_size=(banks, recv_per_bank),
            in0_block_w=in0_block_w,
            out_subblock_h=1,
            out_subblock_w=1,
            out_block_h=1,
            out_block_w=1,
            per_core_M=1,
            per_core_N=1,
            fuse_batch=False,
            fused_activation=None,
            mcast_in0=True,
            gather_in0=False,
            hop_cores=ttnn.CoreRangeSet([]),
            num_global_cb_receivers=recv_per_bank,
            untilize_out=False,
            stream_in1=False,
        ),
    }
    contiguous = strategy == ttnn.ShardDistributionStrategy.CONTIGUOUS_1D
    bank_to_receivers = bh._bank_to_receivers(contiguous, banks, recv_per_bank, banks)
    _space, pipes = bh._make_tensor_prefetcher_pipes(
        device, bank_to_receivers, 4 * in0_block_w * bh._bytes_per_tile(ttnn.bfloat16)
    )
    return setup, pipes


@needs_prefetcher
@pytest.mark.parametrize("weight_layout", list(bh._SPARSE_WEIGHT_LAYOUTS))
@pytest.mark.parametrize("nnz_given", [True, False], ids=["nnz_given", "nnz_none"])
def test_sparse_matmul(device, prefetcher, weight_layout, nnz_given):
    """A host-written mask, fenced: the prefetcher reads it when the request arrives, ahead of the command queue."""
    setup, pipes = _sparse_setup(device, weight_layout)
    with tensor_prefetcher_session(device):
        for run, active in enumerate([(0, 2, 3, 6), (1, 4, 5, 7)]):
            sparsity = bh._to_device_mask(device, bh._sparse_mask(setup["E"], active))
            ttnn.synchronize_device(device)
            out = bh._sparse_matmul_over_pipes(setup, pipes, sparsity, nnz=len(active) if nnz_given else None)
            bh._check_sparse_output(setup, out, active, f"sparse {weight_layout} run={run}")


@needs_prefetcher
@pytest.mark.parametrize(
    "weight_layout,recv_per_bank,in0_block_w",
    [("recv_contig_strided", 1, 1), ("recv_contig_contiguous", 2, 2)],
    ids=["one_receiver_per_bank", "two_tile_K_blocks"],
)
@pytest.mark.parametrize("nnz_given", [True, False], ids=["nnz_given", "nnz_none"])
def test_sparse_matmul_layouts(device, prefetcher, weight_layout, recv_per_bank, in0_block_w, nnz_given):
    """A ROUND_ROBIN_1D expert stack with one receiver per DRAM bank, which ttnn also gives a derived WIDTH_SHARDED
    shard spec, and K blocks of two tiles."""
    setup, pipes = _sparse_setup(device, weight_layout, recv_per_bank=recv_per_bank, in0_block_w=in0_block_w)
    with tensor_prefetcher_session(device):
        for run, active in enumerate([(0, 2, 3, 6), (1, 4, 5, 7)]):
            sparsity = bh._to_device_mask(device, bh._sparse_mask(setup["E"], active))
            ttnn.synchronize_device(device)
            out = bh._sparse_matmul_over_pipes(setup, pipes, sparsity, nnz=len(active) if nnz_given else None)
            bh._check_sparse_output(setup, out, active, f"sparse recv_per_bank={recv_per_bank} run={run}")


def _l1_mask(device, E, active):
    return ttnn.from_torch(
        bh._sparse_mask(E, active),
        device=device,
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        memory_config=ttnn.L1_MEMORY_CONFIG,
    )


def _delay_copy(device):
    # A 2 MiB L1-to-DRAM copy: ttnn.apply_device_delay is not brought up on Quasar.
    zeros = torch.zeros(1, 1, 1024, 1024)
    return tuple(
        ttnn.from_torch(zeros, device=device, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=mc)
        for mc in (ttnn.L1_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG)
    )


def _routed_sparse_matmul(device, setup, pipes, mask_source, sparsity, delay, capture, nnz):
    """The MoE router's ordering: an op held back behind a long copy writes the mask and raises an op signal, and the
    wait queued ahead of the sparse matmul's own request holds the prefetcher until it does."""
    ttnn.copy(*delay)
    ttnn.copy(mask_source, sparsity)
    ttnn.experimental.signal_tensor_prefetcher(device, SIGNAL_ID)
    ttnn.experimental.queue_tensor_prefetcher_wait_for_signal(device, SIGNAL_ID, capture_into_trace=capture)
    return bh._sparse_matmul_over_pipes(setup, pipes, sparsity, nnz=nnz)


@needs_prefetcher
@pytest.mark.parametrize("nnz_given", [True, False], ids=["nnz_given", "nnz_none"])
def test_sparse_matmul_mask_written_by_op(device, prefetcher, nnz_given):
    setup, pipes = _sparse_setup(device)
    sources = [_l1_mask(device, setup["E"], active) for active in SELECTIONS]
    sparsity = bh._to_device_mask(device, bh._sparse_mask(setup["E"], ()))
    delay = _delay_copy(device)
    ttnn.synchronize_device(device)
    with tensor_prefetcher_session(device):
        for run, (source, active) in enumerate(zip(sources, SELECTIONS)):
            nnz = len(active) if nnz_given else None
            out = _routed_sparse_matmul(device, setup, pipes, source, sparsity, delay, False, nnz)
            bh._check_sparse_output(setup, out, active, f"mask written by op run={run}")


@needs_prefetcher
@pytest.mark.parametrize("device_params", [{"trace_region_size": 4 << 20}], indirect=True)
@pytest.mark.parametrize("nnz_given", [True, False], ids=["nnz_given", "nnz_none"])
def test_sparse_matmul_mask_written_in_trace(device, prefetcher, nnz_given):
    setup, pipes = _sparse_setup(device)
    mask_source = _l1_mask(device, setup["E"], SELECTIONS[0])
    sparsity = bh._to_device_mask(device, bh._sparse_mask(setup["E"], ()))
    delay = _delay_copy(device)
    nnz = len(SELECTIONS[0]) if nnz_given else None
    ttnn.synchronize_device(device)
    with tensor_prefetcher_session(device):
        out = _routed_sparse_matmul(device, setup, pipes, mask_source, sparsity, delay, True, nnz)
        bh._check_sparse_output(setup, out, SELECTIONS[0], "in-trace warmup")
        trace_id = ttnn.begin_trace_capture(device, cq_id=0)
        out = _routed_sparse_matmul(device, setup, pipes, mask_source, sparsity, delay, True, nnz)
        ttnn.end_trace_capture(device, trace_id, cq_id=0)
        for replay, active in enumerate(SELECTIONS[1:]):
            host_mask = ttnn.from_torch(bh._sparse_mask(setup["E"], active), dtype=ttnn.bfloat16)
            ttnn.copy_host_to_device_tensor(host_mask, mask_source)
            ttnn.execute_trace(device, trace_id, cq_id=0, blocking=True)
            bh._check_sparse_output(setup, out, active, f"in-trace replay={replay}")
        ttnn.release_trace(device, trace_id)


@pytest.mark.parametrize("fp32_dest_acc_en", [True, False], ids=["fp32_dest", "bf16_dest"])
@pytest.mark.parametrize("with_bias", [False, True], ids=["no_bias", "bias"])
def test_mcast_in0_1d_accumulates_every_K_block(device, fp32_dest_acc_en, with_bias):
    """The legacy 1D mcast_in0 matmul over eight K blocks, no prefetcher. On Quasar its fp32 partials must be reloaded
    through SrcA: marking them UnpackToDest left only the last K block's product."""
    M, K, N = 32, 256, 128
    torch.manual_seed(0)
    a = torch.randn(1, 1, M, K)
    b = torch.randn(1, 1, K, N)
    bias = torch.randn(1, 1, 1, N)
    program_config = ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
        compute_with_storage_grid_size=(2, 2),
        in0_block_w=1,
        out_subblock_h=1,
        out_subblock_w=1,
        out_block_h=1,
        out_block_w=1,
        per_core_M=1,
        per_core_N=1,
        fuse_batch=True,
        fused_activation=None,
        mcast_in0=True,
    )
    compute_kernel_config = ttnn.init_device_compute_kernel_config(
        device.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=fp32_dest_acc_en,
        packer_l1_acc=True,
    )
    out = ttnn.linear(
        ttnn.from_torch(a, device=device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT),
        ttnn.from_torch(b, device=device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT),
        bias=ttnn.from_torch(bias, device=device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT) if with_bias else None,
        program_config=program_config,
        compute_kernel_config=compute_kernel_config,
        dtype=ttnn.bfloat16,
    )
    golden = a @ b + (bias if with_bias else 0)
    assert_with_pcc(golden, ttnn.to_torch(out).float(), 0.999)


# Relative max error vs. an fp64 reference (thresholds from test_matmul_fp32_partials_reload.py): a lossless fp32
# reload reaches ~8e-5, a TF32 one through SrcA 8e-4 to 2.5e-2. A fused bias add bounds the error at ~2e-3.
FP32_REL_TOL = 2e-4
FP32_BIAS_REL_TOL = 3e-3


@pytest.mark.parametrize("packer_l1_acc", [False, True])
@pytest.mark.parametrize("with_bias", [False, True], ids=["no_bias", "bias"])
def test_mcast_in0_1d_fp32_partials_reload(device, request, packer_l1_acc, with_bias):
    """The legacy 1D mcast_in0 matmul with fp32 output over 128 K blocks: the fp32 partials are reloaded without
    rounding to TF32. Inputs are bfloat16-representable, so with HiFi4 the error is fp32 accumulation alone."""
    if is_quasar() and with_bias and not packer_l1_acc:
        request.applymarker(
            pytest.mark.xfail(strict=True, reason="#67010: with a fused bias Quasar reloads the fp32 partials via SrcA")
        )
    M, K, N = 32, 4096, 128
    torch.manual_seed(0)
    a, b, bias = (torch.rand(*shape).to(torch.bfloat16).float() for shape in ((1, 1, M, K), (1, 1, K, N), (1, 1, 1, N)))
    program_config = ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
        compute_with_storage_grid_size=(2, 2),
        in0_block_w=1,
        out_subblock_h=1,
        out_subblock_w=1,
        out_block_h=1,
        out_block_w=1,
        per_core_M=1,
        per_core_N=1,
        fuse_batch=True,
        fused_activation=None,
        mcast_in0=True,
    )
    compute_kernel_config = ttnn.init_device_compute_kernel_config(
        device.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=packer_l1_acc,
    )

    def to_device(t):
        return ttnn.from_torch(t, device=device, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT)

    out = ttnn.linear(
        to_device(a),
        to_device(b),
        bias=to_device(bias) if with_bias else None,
        program_config=program_config,
        compute_kernel_config=compute_kernel_config,
        dtype=ttnn.float32,
    )
    reference = a.double() @ b.double() + (bias.double() if with_bias else 0)
    err = ((ttnn.to_torch(out).double() - reference).abs().max() / reference.abs().max()).item()
    assert err < (FP32_BIAS_REL_TOL if with_bias else FP32_REL_TOL), f"relative max error {err:.3e}"
