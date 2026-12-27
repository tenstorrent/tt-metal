# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""End-to-end tests for the Tensor prefetcher path on single Blackhole.

Every test delivers through DRAM-sender PrefetcherPipes
(``ttnn.experimental.create_prefetcher_pipes_for_tensor_prefetcher``):

1. Matmul consumers, PCC vs ``torch.matmul``: batched gather-in0 over legacy K-row-major
   weights (``test_tensor_prefetcher_gather_in0_pipes_krow_major``, including the
   Llama-3.1-8B ring=64 production shapes), streaming and K-order gather-in0 over
   receiver-contiguous weights, and mcast-in0 over either layout. A K-row-major K-row too wide
   for one DRISC stage half is chunked across the bank's receivers (M > 1), which is what
   unlocks FF1 (K=4096 N=14336) at ring=64.

2. Multi-tensor smoke against a discard receiver: several weights queued many times in one
   flattened request list, which splits across request pages.

3. Trace capture/replay and command-queue fencing: a (queue request + consuming linear) pair
   captured into a trace and replayed, and ``wait_for_cq_on_tensor_prefetcher`` in each of its
   spellings. See the comments on those tests for the capture-vs-replay semantics they cover.
"""

import contextlib
import gc
import math
import time
import zlib
import pytest
import torch
import ttnn
from loguru import logger

from tt_py_test_utils_common.utility_functions import run_for_blackhole, skip_for_slow_dispatch
from tests.tt_eager.python_api_testing.sweep_tests.comparison_funcs import comp_pcc
from tests.ttnn.unit_tests.operations.prefetcher_common import (
    round_up as _round_up,
    bytes_per_tile as _bytes_per_tile,
    bank_receivers_strided as _bank_receivers_strided,
    bank_receivers_contiguous as _bank_receivers_contiguous,
    make_recv_contig_weight as _make_recv_contig_weight,
    make_recv_contig_grouped_weight as _make_recv_contig_grouped_weight,
    recv_contig_weight_memory_config as _recv_contig_weight_memory_config,
    make_krow_major_weight as _make_krow_major_weight,
    krow_major_weight_memory_config as _krow_major_weight_memory_config,
    make_tensor_prefetcher_pipes as _make_tensor_prefetcher_pipes,
    tensor_prefetcher_session,
    require_tensor_prefetcher,
)

# DRAM bank count is queried at runtime via `device.dram_grid_size().x`:
#   - P150/P300 (unharvested): 8 banks → ring=8*recv_per_bank.
#   - P100 (1 column harvested): 7 banks → ring=7*recv_per_bank.
# The receiver grid is laid out as `num_dram_banks` columns × `recv_per_bank` rows so the
# rectangle is always clean. Test names that suggest a fixed ring size (e.g. "r64") refer
# to the unharvested case; on P100 the same parametrization runs at ring=7*recv_per_bank.


pytestmark = run_for_blackhole("Tensor prefetcher requires Blackhole")


@pytest.fixture(autouse=True)
def _require_tensor_prefetcher(device):
    require_tensor_prefetcher(device)


def _core_range(x, y):
    """The one-core CoreRange at grid cell (x, y)."""
    return ttnn.CoreRange(ttnn.CoreCoord(x, y), ttnn.CoreCoord(x, y))


def _bank_to_receivers(contiguous: bool, num_dram_banks: int, recv_per_bank: int, ring_cols: int):
    """Pair each DRAM bank with the receivers its shards go to: contiguous ring positions for
    CONTIGUOUS_1D and K-row-major weights, strided ones for ROUND_ROBIN_1D."""
    if contiguous:
        return [(b, _bank_receivers_contiguous(b, recv_per_bank, ring_cols=ring_cols)) for b in range(num_dram_banks)]
    return [
        (b, _bank_receivers_strided(b, recv_per_bank, num_dram_banks, ring_cols=ring_cols))
        for b in range(num_dram_banks)
    ]


def _hifi4_compute_kernel_config(device):
    """The HiFi4, fp32-accumulating compute config every matmul in this file runs with."""
    return ttnn.init_device_compute_kernel_config(
        device.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=True,
        dst_full_sync_en=True,
    )


# ---------------------------------------------------------------------------
# Parameterized shape coverage over K-row-major weights (PCC vs torch.matmul)
# ---------------------------------------------------------------------------
# Parameterize over (K, N) and (recv_per_bank, dtype). K and N are in tiles of
# (ring_size, n_tiles_per_recv) units so the shapes work out cleanly across rings:
#   K = k_tiles_per_shard * ring_size * TILE_SIZE
#   N = ring_size * n_tiles_per_receiver * TILE_SIZE
# Constraint: K_tiles_total = k_tiles_per_shard * ring_size must be a multiple of ring_size
# (trivially true by construction) so gather_in0 doesn't pad K.
@pytest.mark.parametrize(
    "name,k_tiles_per_shard,n_tiles_per_receiver,recv_per_bank,dtype,ring_layers,ring_misalign_bytes",
    [
        # --- ring = num_dram_banks (recv_per_bank=1, bf16) ---
        ("qkv_small", 8, 1, 1, ttnn.bfloat16, 1, 0),  # K=256, N=8*32
        ("qkv_med", 16, 1, 1, ttnn.bfloat16, 1, 0),  # K=512, N=8*32
        ("qkv_large", 32, 1, 1, ttnn.bfloat16, 1, 0),  # K=1024, N=8*32
        ("ff_wide", 8, 2, 1, ttnn.bfloat16, 1, 0),  # K=256, N=8*2*32
        ("ff_widest", 16, 4, 1, ttnn.bfloat16, 1, 0),  # K=512, N=8*4*32
        # --- Llama-3.1-8B production shapes at ring=64 (recv_per_bank=8, bf8_b) ---
        # K=4096, all use k_tiles_per_shard=2 (= 4096/64/32).
        ("o_proj_r64", 2, 2, 8, ttnn.bfloat8_b, 1, 0),  # K=4096, N=4096
        ("qkv_bf8_r64", 2, 6, 8, ttnn.bfloat8_b, 1, 0),  # K=4096, N=12288 (combined Q+K+V at bf8_b)
        ("ff1_r64", 2, 7, 8, ttnn.bfloat8_b, 1, 0),  # K=4096, N=14336 (FF1 gate/up)
        # --- Two layers resident: the second matmul's layer starts where the first ended. ---
        ("qkv_small_two_layers", 8, 1, 1, ttnn.bfloat16, 2, 0),
        # --- Ragged ring: one L1_ALIGNMENT past a whole layer, which the pipe leaves as a trailing
        # gap at every wrap. ---
        ("qkv_small_misaligned", 8, 1, 1, ttnn.bfloat16, 1, 16),
        ("ff_wide_misaligned", 8, 2, 1, ttnn.bfloat16, 1, 16),
    ],
)
def test_tensor_prefetcher_gather_in0_pipes_krow_major(
    device, name, k_tiles_per_shard, n_tiles_per_receiver, recv_per_bank, dtype, ring_layers, ring_misalign_bytes
):
    """Batched (stream_in1=False) gather-in0 over legacy K-row-major (WIDTH_SHARDED) weights, one pipe
    per bank. Receiver layout: each bank's receivers sit at row-major-adjacent ring positions
    [b*recv_per_bank, (b+1)*recv_per_bank), the order the sender slices the bank's shard in. The ring
    holds `ring_layers` whole layers, plus a ragged tail in the misaligned cases. Runs twice, so the
    second run starts mid-ring when the ring is deeper than one layer, and hits the program cache."""
    setup = _streaming_gather_in0_setup(
        device,
        name,
        k_tiles_per_shard,
        n_tiles_per_receiver,
        recv_per_bank,
        dtype,
        None,
        out_subblock_w=min(n_tiles_per_receiver, 8),
        stream_in1=False,
    )
    _space, pipes = _make_tensor_prefetcher_pipes(
        device,
        setup["bank_to_receivers"],
        ring_layers * setup["ring_size"] * setup["entry_size"] + ring_misalign_bytes,
        single_sender=True,
    )
    _prefetch_and_check_runs_over_pipes(
        device,
        setup,
        pipes,
        _hifi4_compute_kernel_config(device),
        f"gather_in0_pipes_krow_major {name}",
        runs=2,
        pcc_threshold=0.999 if dtype == ttnn.bfloat16 else 0.99,
    )


# ---------------------------------------------------------------------------
# Ring sizing per consumer
# ---------------------------------------------------------------------------
def _krow_major_program_config(ring_cols, ring_rows, recv_per_bank, in0_block_w, per_core_N, *, gather):
    """A 1D matmul config for a K-row-major weight, as either consumer."""
    return ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
        compute_with_storage_grid_size=(ring_cols, ring_rows),
        in0_block_w=in0_block_w,
        out_subblock_h=1,
        out_subblock_w=1,
        per_core_M=1,
        per_core_N=per_core_N,
        fuse_batch=True,
        fused_activation=None,
        mcast_in0=not gather,
        gather_in0=gather,
        hop_cores=ttnn.CoreRangeSet([]),
        num_global_cb_receivers=recv_per_bank,
        untilize_out=False,
        stream_in1=False,
    )


def test_tensor_prefetcher_pipes_sized_per_consumer(device, expect_error):
    """Each consumer sharing a pipe set checks the ring against its own window, not against the
    largest K-block paired with the largest block count over every consumer.

    A batched gather (small K-blocks, whole layer resident) beside an mcast (large K-blocks,
    double-buffered window) is the case that separates the two rules: the cross-consumer product asks
    for the gather's block count at the mcast's block size, which neither consumer needs. A ring of
    exactly the larger floor serves both. One alignment unit less still serves the gather, whose floor
    is lower, and is rejected only by the mcast it is too small for.
    """
    # A bfloat8_b gather keeps its floor below the bfloat16 mcast's on every bank count.
    gather = _streaming_gather_in0_setup(device, "sized_gather", 1, 1, 2, ttnn.bfloat8_b, None, stream_in1=False)
    # in0_block_w divides the mcast's two-tile activation shard.
    mcast = _mcast_in0_pipe_setup(device, "krow_major", per_core_N=4, dtype=ttnn.bfloat16, in0_block_w=2)
    gather_floor = gather["ring_size"] * gather["entry_size"]
    mcast_floor = 2 * mcast["entry_size"]
    exact_ring = max(gather_floor, mcast_floor)
    assert mcast_floor > gather_floor, "the mcast has to hold the larger floor for the short ring to separate them"
    # The cross-consumer product would demand this much.
    assert mcast["entry_size"] * gather["ring_size"] > exact_ring

    # Both sets up front: pipe rings come from the persistent L1 arena, which refuses a core that a
    # live Program has sealed.
    _exact_space, exact_pipes = _make_tensor_prefetcher_pipes(
        device, gather["bank_to_receivers"], exact_ring, single_sender=True
    )
    l1_alignment = ttnn.get_l1_alignment(device)  # a pipe ring is a whole number of these
    _short_space, short_pipes = _make_tensor_prefetcher_pipes(
        device, gather["bank_to_receivers"], exact_ring - l1_alignment, single_sender=True
    )

    compute_kernel_config = _hifi4_compute_kernel_config(device)
    with tensor_prefetcher_session(device):
        for label, setup, pcc_threshold in (("gather", gather, 0.99), ("mcast", mcast, 0.999)):
            _prefetch_and_check_over_pipes(
                setup,
                exact_pipes,
                setup["pt_act"].float() @ setup["pt_weight"].float(),
                compute_kernel_config,
                f"pipes_sized_per_consumer {label} exact ring",
                pcc_threshold=pcc_threshold,
            )
        _prefetch_and_check_over_pipes(
            gather,
            short_pipes,
            gather["pt_act"].float() @ gather["pt_weight"].float(),
            compute_kernel_config,
            "pipes_sized_per_consumer gather short ring",
            pcc_threshold=0.99,
        )
        with expect_error(RuntimeError, "at least 2 in1 K-blocks"):
            _linear_over_pipes(mcast, short_pipes)


# ---------------------------------------------------------------------------
# Multi-tensor smoke (discard receiver)
# ---------------------------------------------------------------------------
_MT_NUM_RECV_PER_BANK = 2
_MT_K = 2048
# N must be divisible by `num_dram_banks * _MT_NUM_RECV_PER_BANK * TILE_SIZE` for any
# supported BH bank count. lcm(7, 8) * 2 * 32 = 56 * 64 = 3584, so 3584 works on both
# P100 (7 banks) and P150/P300 (8 banks). The Tensor prefetcher auto-derives K-sub
# blocking from the DRISC L1 budget; K=2048 lands on the K-sub-with-M=1 path here.
_MT_N = 3584
_MT_TILE_BYTES = 1088  # bf8_b


def _make_mt_weight(device, seed: int, num_dram_banks: int) -> ttnn.Tensor:
    torch.manual_seed(seed)
    return _make_krow_major_weight(device, torch.randn(1, 1, _MT_K, _MT_N), num_dram_banks, ttnn.bfloat8_b)


@pytest.mark.parametrize("num_tensors,num_layers", [(1, 1), (2, 1), (3, 1), (2, 5), (3, 10)])
def test_tensor_prefetcher_multi_tensor(device, num_tensors, num_layers):
    """Several K-row-major weights, each queued num_layers times in one flattened list (which splits
    across request pages), delivered through one pipe per bank and drained by a discard receiver."""
    num_dram_banks = device.dram_grid_size().x
    ring_size = num_dram_banks * _MT_NUM_RECV_PER_BANK
    weights = [_make_mt_weight(device, seed=0xB100 + i, num_dram_banks=num_dram_banks) for i in range(num_tensors)]

    # A K-row-major weight is cut into ceil(k_tiles / ring_size)-tile K-blocks.
    k_block_w_tiles = (_MT_K // ttnn.TILE_SIZE + ring_size - 1) // ring_size
    n_tiles_per_recv = (_MT_N // num_dram_banks // _MT_NUM_RECV_PER_BANK) // ttnn.TILE_SIZE
    push_page_size = k_block_w_tiles * n_tiles_per_recv * _MT_TILE_BYTES

    bank_to_receivers = [
        (b, _bank_receivers_contiguous(b, _MT_NUM_RECV_PER_BANK, ring_cols=num_dram_banks))
        for b in range(num_dram_banks)
    ]
    _space, pipes = _make_tensor_prefetcher_pipes(
        device, bank_to_receivers, ring_size * push_page_size, single_sender=True
    )

    with tensor_prefetcher_session(device):
        ttnn.experimental.queue_tensor_prefetcher_request(
            device, [(w, ring_size) for w in weights] * num_layers, prefetcher_pipes=pipes
        )
        ttnn.experimental.test_tensor_prefetcher_pipe_consumer(
            device,
            num_iters=num_layers * num_tensors * ring_size,
            page_size_bytes=push_page_size,
            prefetcher_pipes=pipes,
        )


def test_tensor_prefetcher_block_count_rejects_uneven_krow_major_fanout(device, expect_error):
    """A K-row-major weight is sliced by one receivers-per-bank count, so pipes whose banks drive
    different receiver counts that still average out are rejected rather than delivering the wrong
    pages: by the matmul block-count check, and by the queue itself when no matmul checks first."""
    num_dram_banks = device.dram_grid_size().x
    if num_dram_banks < 3:
        pytest.skip(f"uneven fan-out needs at least 3 DRAM banks; device has {num_dram_banks}")
    recv_per_bank = 2
    receiver_count = num_dram_banks * recv_per_bank
    dtype = ttnn.bfloat16

    # Same total receivers as a uniform recv_per_bank=2 mapping, redistributed so bank 0 gives up a
    # receiver to bank 1.
    uneven_receiver_counts = [1, 3] + [recv_per_bank] * (num_dram_banks - 2)
    bank_to_receivers = []
    next_ring_pos = 0
    for bank, count in enumerate(uneven_receiver_counts):
        cores = []
        for pos in range(next_ring_pos, next_ring_pos + count):
            core = ttnn.CoreCoord(pos % num_dram_banks, pos // num_dram_banks)
            cores.append(ttnn.CoreRange(core, core))
        bank_to_receivers.append((bank, ttnn.CoreRangeSet(cores)))
        next_ring_pos += count

    per_core_N = 1
    weight = _make_krow_major_weight(
        device,
        torch.zeros(1, 1, 2 * receiver_count * ttnn.TILE_SIZE, receiver_count * ttnn.TILE_SIZE),
        num_dram_banks=num_dram_banks,
        dtype=dtype,
    )
    program_config = _krow_major_program_config(
        num_dram_banks, recv_per_bank, recv_per_bank, in0_block_w=1, per_core_N=per_core_N, gather=False
    )
    _space, pipes = _make_tensor_prefetcher_pipes(
        device, bank_to_receivers, 4 * per_core_N * _bytes_per_tile(dtype), single_sender=True
    )
    with expect_error(RuntimeError, "sliced by one receivers-per-bank count"):
        ttnn.experimental.tensor_prefetcher_block_count_for_matmul_1d(program_config, weight, prefetcher_pipes=pipes)
    with tensor_prefetcher_session(device):
        with expect_error(RuntimeError, "requires exactly one primary sender per DRAM bank"):
            ttnn.experimental.queue_tensor_prefetcher_request(
                device, [(weight, receiver_count)], prefetcher_pipes=pipes
            )


# ---------------------------------------------------------------------------
# Receiver-contiguous DRAM layout smoke
# ---------------------------------------------------------------------------
# Allocates DRAM weight via NdShardSpec with `num_shards = ring_size`
# (over-subscribed: more shards than DRAM banks). The manager auto-detects
# this from buffer_distribution_spec().num_shards() and dispatches to the
# receiver-contiguous compute_tensor_geom path. The pipes' bank pairing is built
# so shard index == ring position, matching the round-robin shard-to-bank
# placement. Receiver is the discard consumer (smoke: no PCC check yet).


@pytest.mark.parametrize("num_tensors,num_layers", [(1, 1), (2, 1), (2, 5)])
def test_tensor_prefetcher_recv_contig_smoke(device, num_tensors, num_layers):
    num_dram_banks = device.dram_grid_size().x
    num_recv_per_bank = _MT_NUM_RECV_PER_BANK
    num_receivers = num_dram_banks * num_recv_per_bank
    ring_size = num_receivers

    # A receiver-contiguous weight needs its K-tiles cut into whole ring_size K-blocks: four tiles
    # each, which is _MT_K on 8 banks.
    K = ring_size * 4 * ttnn.TILE_SIZE
    N = _MT_N
    n_per_recv = N // ring_size

    weights = []
    for i in range(num_tensors):
        torch.manual_seed(0xC400 + i)
        pt = torch.randn(1, 1, K, N)
        weights.append(_make_recv_contig_weight(device, pt, num_dram_banks, ring_size, ttnn.bfloat8_b))

    k_tiles = K // ttnn.TILE_SIZE
    k_block_w_tiles = (k_tiles + ring_size - 1) // ring_size
    n_tiles_per_recv = n_per_recv // ttnn.TILE_SIZE
    push_page_size = k_block_w_tiles * n_tiles_per_recv * _MT_TILE_BYTES

    bank_to_receivers = [
        (b, _bank_receivers_strided(b, num_recv_per_bank, num_dram_banks, ring_cols=num_dram_banks))
        for b in range(num_dram_banks)
    ]
    _space, pipes = _make_tensor_prefetcher_pipes(
        device, bank_to_receivers, ring_size * push_page_size, single_sender=True
    )

    with tensor_prefetcher_session(device):
        ttnn.experimental.queue_tensor_prefetcher_request(
            device, [(w, ring_size) for w in weights] * num_layers, prefetcher_pipes=pipes
        )
        ttnn.experimental.test_tensor_prefetcher_pipe_consumer(
            device,
            num_iters=num_layers * num_tensors * ring_size,
            page_size_bytes=push_page_size,
            prefetcher_pipes=pipes,
        )


# ---------------------------------------------------------------------------
# Trace capture / replay
# ---------------------------------------------------------------------------
# `queue_tensor_prefetcher_request` does not go through the command queue: it
# serializes a request into socket pages and a host worker thread fans them out to
# the DRAM sender cores over NOC. Whether a request is *captured* into a trace — held
# back, then re-sent on every `execute_trace` of that trace — or sent immediately is a
# host-side routing decision with two inputs: the request's `capture_into_trace` flag,
# and whether the calling thread's current command queue is mid trace-capture.


class _TraceCase:
    """One pipe-fed matmul, shared by the tests in this section: a persistent activation,
    one DRAM weight, the pipes the prefetcher fills, and `num_weight_values` sets of weight
    values the test can write into that weight with `write_weight`, each with its own
    torch reference.

    Rewriting the weight is how the tests tell a captured request from one that was sent
    immediately. A request reads DRAM when the DRISC processes it, so a request held for
    replay reads the weight as it stands at replay time, while one sent during capture
    read it as it stood then. Overwrite the weight after recording the trace, and the
    matmul output says which happened — no reliance on a hang.
    """

    def __init__(self, device, num_weight_values=1, seed_tag=b"trace_replay", write_cq=0):
        self.device = device

        # ---- Topology (qkv_small shape; adapts to harvested DRAM bank counts) ----
        num_dram_banks = device.dram_grid_size().x
        num_receivers_per_bank = 1
        ring_size = num_dram_banks * num_receivers_per_bank
        ring_cols = num_dram_banks
        ring_rows = num_receivers_per_bank
        dtype = ttnn.bfloat16
        self.ring_size = ring_size
        self.dtype = dtype

        receiver_core_range_set = ttnn.CoreRangeSet(
            {ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(ring_cols - 1, ring_rows - 1))}
        )

        M = 32
        k_tiles_per_shard = 8
        n_tiles_per_receiver = 1
        K = k_tiles_per_shard * ring_size * ttnn.TILE_SIZE
        N = ring_size * n_tiles_per_receiver * ttnn.TILE_SIZE

        torch.manual_seed(zlib.crc32(seed_tag))
        pt_weights = [torch.randn(1, 1, K, N) for _ in range(num_weight_values)]
        pt_act = torch.randn(1, 1, M, K)

        # ---- Weight (B): width-sharded in DRAM across the banks ----
        dram_core_range_set = ttnn.CoreRangeSet(
            {ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(num_dram_banks - 1, 0))}
        )
        weight_mem_config = ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.WIDTH_SHARDED,
            ttnn.BufferType.DRAM,
            ttnn.ShardSpec(dram_core_range_set, [K, N // num_dram_banks], ttnn.ShardOrientation.ROW_MAJOR),
        )

        # ---- Activation (A): width-sharded on receiver cores; persistent across replays ----
        K_per_shard = _round_up(math.ceil(K / ring_size), ttnn.TILE_SIZE)
        act_mem_config = ttnn.create_sharded_memory_config(
            shape=(M, K_per_shard),
            core_grid=receiver_core_range_set,
            strategy=ttnn.ShardStrategy.WIDTH,
            orientation=ttnn.ShardOrientation.ROW_MAJOR,
            use_height_and_width_as_shard_shape=True,
        )

        # Host copies of each value set, kept so write_weight can push them into the one
        # device weight later.
        self.host_weights = [ttnn.from_torch(w, dtype=dtype, layout=ttnn.TILE_LAYOUT) for w in pt_weights]

        # `write_cq` is the queue these host-to-device writes go out on — what
        # wait_for_cq_on_tensor_prefetcher is asked to fence against.
        self.write_cq = write_cq
        with ttnn.command_queue(write_cq):
            self.weight = ttnn.as_tensor(
                pt_weights[0], device=device, dtype=dtype, memory_config=weight_mem_config, layout=ttnn.TILE_LAYOUT
            )
            self.act = ttnn.from_torch(
                pt_act, device=device, dtype=dtype, layout=ttnn.TILE_LAYOUT, memory_config=act_mem_config
            )

        # ---- Matmul program config (1D-mcast gather_in0) ----
        out_block_h = M // ttnn.TILE_SIZE
        out_block_w = N // ring_size // ttnn.TILE_SIZE
        out_subblock_w = min(out_block_w, 8)
        while out_subblock_w > 1 and out_block_w % out_subblock_w != 0:
            out_subblock_w -= 1
        self.program_config = ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
            compute_with_storage_grid_size=(ring_cols, ring_rows),
            in0_block_w=1,
            out_subblock_h=1,
            out_subblock_w=out_subblock_w,
            per_core_M=out_block_h,
            per_core_N=out_block_w,
            fuse_batch=True,
            fused_activation=None,
            mcast_in0=False,
            gather_in0=True,
            hop_cores=ttnn.CoreRangeSet([]),
            num_global_cb_receivers=num_receivers_per_bank,
            untilize_out=False,
        )

        # ---- DRAM-sender PrefetcherPipes: one layer deep, which a batched gather needs ----
        tile_bytes = _bytes_per_tile(dtype)
        in1_block_size_bytes = k_tiles_per_shard * n_tiles_per_receiver * tile_bytes
        self.bank_to_receivers = [
            (b, _bank_receivers_contiguous(b, num_receivers_per_bank, ring_cols)) for b in range(num_dram_banks)
        ]
        self.pipe_ring_bytes = ring_size * in1_block_size_bytes
        self.pipe_space, self.pipes = _make_tensor_prefetcher_pipes(
            device, self.bank_to_receivers, self.pipe_ring_bytes
        )

        self.out_mem_config = ttnn.create_sharded_memory_config(
            shape=(M, N // ring_size),
            core_grid=receiver_core_range_set,
            strategy=ttnn.ShardStrategy.WIDTH,
            orientation=ttnn.ShardOrientation.ROW_MAJOR,
            use_height_and_width_as_shard_shape=True,
        )
        self.compute_kernel_config = _hifi4_compute_kernel_config(device)

        self.expected = [pt_act.float() @ w.float() for w in pt_weights]

    def write_weight(self, value_index):
        """Overwrite the DRAM weight in place with value set `value_index`, and wait for
        the write to land. In place matters: a captured request holds the addresses it was
        queued with, so this is what changes what a replay of it reads."""
        # A request that already went out may still be reading this weight: the DRISC DMAs
        # from DRAM when it processes the request, and nothing host-side reports that as
        # finished. Sleep first so the overwrite cannot land under an in-flight read — 50 ms
        # against a per-layer DMA measured in microseconds.
        time.sleep(0.05)
        ttnn.copy_host_to_device_tensor(self.host_weights[value_index], self.weight, cq_id=self.write_cq)
        ttnn.synchronize_device(self.device)

    def queue(self, **kwargs):
        """Queue one layer of the weight into the pipes. Passes no `capture_into_trace` of its
        own unless a test names one, so the binding default applies."""
        ttnn.experimental.queue_tensor_prefetcher_request(
            self.device, [(self.weight, self.ring_size)], prefetcher_pipes=self.pipes, **kwargs
        )

    def linear(self, prefetcher_pipes=None, **kwargs):
        """Run the matmul over one layer in the pipes. in1 comes from the pipes, so the output
        reflects whatever the prefetcher put there, not the weight tensor passed here."""
        return ttnn.linear(
            self.act,
            self.weight,
            program_config=self.program_config,
            prefetcher_pipes=self.pipes if prefetcher_pipes is None else prefetcher_pipes,
            memory_config=self.out_mem_config,
            compute_kernel_config=self.compute_kernel_config,
            dtype=self.dtype,
            **kwargs,
        )

    def prefetch_and_linear(self, **kwargs):
        """Queue a layer and run the matmul over it, through the paired call production
        uses. Unlike `queue`, this one asks to be captured (`capture_into_trace=True`)."""
        return ttnn.experimental.tensor_prefetcher_matmul.prefetch_and_linear(
            self.act,
            self.weight,
            prefetcher_pipes=self.pipes,
            program_config=self.program_config,
            memory_config=self.out_mem_config,
            compute_kernel_config=self.compute_kernel_config,
            dtype=self.dtype,
            **kwargs,
        )

    def check(self, torch_out, value_index):
        """(passing, message) for a readback against act @ weight-value-set value_index."""
        return comp_pcc(self.expected[value_index], torch_out, 0.999)


@pytest.mark.parametrize("device_params", [{"trace_region_size": 23887872}], indirect=True)
@pytest.mark.parametrize("replay_count", [1, 3])
def test_tensor_prefetcher_trace_replay(device, replay_count):
    """Capture a (prefetcher-request + linear) pair into a trace and replay it
    `replay_count` times; each replay must refill the pipes and produce the right
    matmul output."""
    case = _TraceCase(device)

    with tensor_prefetcher_session(device):
        # ---- Warmup: compile kernels + balance the pipes before trace capture. The
        # queue here is sent immediately (cq 0 not capturing) and consumed by the matmul. ----
        logger.info("Warmup (compile) run")
        tt_out = case.prefetch_and_linear()
        ttnn.synchronize_device(device)
        passing, msg = case.check(ttnn.to_torch(tt_out), 0)
        assert passing, f"warmup PCC failed: {msg}"

        # ---- Capture: the queue request is captured into the trace (cq 0 mid-capture),
        # NOT sent now. The linear is captured too. ----
        logger.info("Capturing trace")
        trace_id = ttnn.begin_trace_capture(device, cq_id=0)
        tt_out = case.prefetch_and_linear()
        ttnn.end_trace_capture(device, trace_id, cq_id=0)

        # ---- Replay: each execute_trace must replay the captured prefetcher request
        # (refilling the pipes) and the matmul. ----
        for i in range(replay_count):
            logger.info(f"Replay {i + 1}/{replay_count}")
            ttnn.execute_trace(device, trace_id, cq_id=0, blocking=True)
            passing, msg = case.check(ttnn.to_torch(tt_out), 0)
            assert passing, f"replay {i + 1} PCC failed: {msg}"

        ttnn.release_trace(device, trace_id)


def test_tensor_prefetcher_command_list_moves_pipes(device):
    """A recorded request and linear replay, and update_args moves the linear to other pipes, taking the
    request with it."""
    case = _TraceCase(device, num_weight_values=2, seed_tag=b"command_list_moves_pipes")
    _moved_space, moved = _make_tensor_prefetcher_pipes(device, case.bank_to_receivers, case.pipe_ring_bytes)
    assert moved[0].buffer_address() != case.pipes[0].buffer_address()
    with tensor_prefetcher_session(device):
        builder = ttnn.CommandListBuilder(device)
        with builder:
            case.queue()
            tt_out = case.linear(prefetcher_pipes=ttnn.CmdListParam(case.pipes, "pipes"))
        command_list = builder.build()
        builder.deallocate()
        for target in (case.pipes, moved):
            command_list.update_args({"pipes": target})
            if target is moved:
                # Park weight 1 in the recorded pipes so a no-op update_args reads weight 1 instead of weight 0.
                case.write_weight(1)
                case.queue()
                case.write_weight(0)
            for replay in range(2):
                command_list.enqueue()
                passing, msg = case.check(ttnn.to_torch(tt_out), 0)
                assert passing, f"{'moved' if target is moved else 'recorded'} pipes, replay {replay}: {msg}"
            if target is moved:
                unmoved_out = case.linear()
                passing, msg = case.check(ttnn.to_torch(unmoved_out), 1)
                assert passing, f"recorded pipes did not keep weight 1 untouched: {msg}"
        command_list.deallocate()


# The next two tests both work by overwriting the DRAM weight after recording the trace,
# then replaying once. A request reads DRAM when the DRISC processes it, so the matmul
# output names the moment the request went out: the post-overwrite values mean it was held
# and replayed, the pre-overwrite values mean it went out during capture. They are each
# other's failure signature, and neither can regress into a hang — one layer is queued and
# one matmul runs it either way.
#
# The overwrite assumes a request queued during capture has already read DRAM by the time
# the new values land; `write_weight` sleeps to guarantee it, since there is no host-visible
# request-completion signal to wait on instead.
@pytest.mark.parametrize("device_params", [{"trace_region_size": 23887872, "num_command_queues": 2}], indirect=True)
@pytest.mark.parametrize("cq_id", [0, 1])
def test_tensor_prefetcher_trace_capture_on_queue(device, cq_id):
    """A request asking to be captured must land in the trace being recorded on the queue
    the caller named — including a queue that is not the default 0.

    Which queue is consulted follows ttnn's usual convention: the `queue_id` keyword is
    consumed by the operation wrapper and applied by making that queue the thread's current
    one, so the C++ layer never sees it. A keyword dropped anywhere along that chain leaves
    the prefetch resolving against some other queue, which is not recording, and the request
    goes out during capture instead of being held."""
    case = _TraceCase(device, num_weight_values=2, seed_tag=b"trace_capture_on_queue")

    with tensor_prefetcher_session(device):
        # Warmup on the same queue: trace capture needs the matmul program already cached,
        # and this leaves the pipes empty.
        tt_out = case.prefetch_and_linear(queue_id=cq_id)
        ttnn.synchronize_device(device)
        passing, msg = case.check(ttnn.to_torch(tt_out), 0)
        assert passing, f"warmup PCC failed: {msg}"

        trace_id = ttnn.begin_trace_capture(device, cq_id=cq_id)
        tt_out = case.prefetch_and_linear(queue_id=cq_id)
        ttnn.end_trace_capture(device, trace_id, cq_id=cq_id)

        case.write_weight(1)

        ttnn.execute_trace(device, trace_id, cq_id=cq_id, blocking=True)
        replayed = ttnn.to_torch(tt_out)
        ttnn.release_trace(device, trace_id)

    passing, msg = case.check(replayed, 1)
    assert passing, (
        f"replay on cq {cq_id} did not match the weight written after recording: {msg}. "
        f"Matching the pre-recording weight instead means the request went out during "
        f"capture, i.e. queue_id={cq_id} never reached the prefetch half."
    )


@pytest.mark.parametrize("device_params", [{"trace_region_size": 23887872}], indirect=True)
def test_tensor_prefetcher_request_not_captured_by_default(device):
    """Without `capture_into_trace`, a request goes out immediately even when the current
    queue is mid trace-capture.

    This is the tri-state the flag exists for: `capture_into_trace=False` means "never
    captured", which is not the same as "no queue is recording". A caller on a thread that
    happens to be inside a capture region can still ask for an immediate send, and that
    request must not be re-sent on every `execute_trace`."""
    case = _TraceCase(device, num_weight_values=2, seed_tag=b"not_captured_by_default")

    with tensor_prefetcher_session(device):
        tt_out = case.prefetch_and_linear()
        ttnn.synchronize_device(device)
        passing, msg = case.check(ttnn.to_torch(tt_out), 0)
        assert passing, f"warmup PCC failed: {msg}"

        trace_id = ttnn.begin_trace_capture(device, cq_id=0)
        # Mid-capture, at the binding default: goes out now, reading the weight as it
        # currently stands. The linear below is captured, as any op in this region is.
        case.queue()
        tt_out = case.linear()
        ttnn.end_trace_capture(device, trace_id, cq_id=0)

        case.write_weight(1)

        ttnn.execute_trace(device, trace_id, cq_id=0, blocking=True)
        replayed = ttnn.to_torch(tt_out)
        ttnn.release_trace(device, trace_id)

    passing, msg = case.check(replayed, 0)
    assert passing, (
        f"replay did not match the weight as it stood during recording: {msg}. Matching the "
        f"weight written afterwards means the request was captured and re-read DRAM on "
        f"replay, which capture_into_trace=False must not do."
    )


# ---------------------------------------------------------------------------
# Fencing against a command queue
# ---------------------------------------------------------------------------
# `wait_for_cq_on_tensor_prefetcher`'s queue argument reaches the C++ layer only in its
# positional form: a `cq_id=` keyword is consumed by the operation wrapper and applied
# by making that queue the thread's current one. That is why the binding defaults to
# None (resolve whatever queue is current) rather than to 0 — a `uint8_t = 0` default
# would silently fence queue 0 for the keyword and context forms.
@pytest.mark.parametrize("device_params", [{"num_command_queues": 2}], indirect=True)
@pytest.mark.parametrize("cq_id", [0, 1])
@pytest.mark.parametrize("form", ["positional", "keyword", "context"])
def test_tensor_prefetcher_wait_for_cq_queue_forms(device, cq_id, form):
    """All three spellings must fence the queue the weight was written on, on a
    non-default queue as much as on queue 0."""
    case = _TraceCase(device, seed_tag=b"wait_for_cq_forms", write_cq=cq_id)

    with tensor_prefetcher_session(device):
        if form == "positional":
            ttnn.experimental.wait_for_cq_on_tensor_prefetcher(device, cq_id)
        elif form == "keyword":
            ttnn.experimental.wait_for_cq_on_tensor_prefetcher(device, cq_id=cq_id)
        else:
            with ttnn.command_queue(cq_id):
                ttnn.experimental.wait_for_cq_on_tensor_prefetcher(device)

        tt_out = case.prefetch_and_linear(queue_id=cq_id)
        ttnn.synchronize_device(device)
        out_torch = ttnn.to_torch(tt_out)

    passing, msg = case.check(out_torch, 0)
    assert passing, f"PCC failed after fencing cq {cq_id} in its {form} form: {msg}"


@pytest.mark.parametrize("device_params", [{"num_command_queues": 2}], indirect=True)
def test_tensor_prefetcher_wait_for_cq_rejects_unknown_queue(device, expect_error):
    """A queue id the device does not have must raise, not fall back to queue 0."""
    _TraceCase(device, seed_tag=b"wait_for_cq_unknown")

    with tensor_prefetcher_session(device):
        # device_params above opens 2 command queues, so 2 is one past the last.
        with expect_error(RuntimeError, "is out of range"):
            ttnn.experimental.wait_for_cq_on_tensor_prefetcher(device, 2)


def test_tensor_prefetcher_signal_wait_holds_request(device):
    """A request queued behind a wait on an op signal reads DRAM only once the signal arrives. The weight
    is rewritten on the command queue after the request is queued -- and after a pause in which an
    unheld request would have read it -- and the signal follows the write on that queue, so the matmul
    must see the rewritten values."""
    case = _TraceCase(device, num_weight_values=2, seed_tag=b"signal_wait_holds")
    signal_id = 2

    with tensor_prefetcher_session(device):
        ttnn.experimental.queue_tensor_prefetcher_wait_for_signal(device, signal_id)
        case.queue()
        time.sleep(0.05)
        ttnn.copy_host_to_device_tensor(case.host_weights[1], case.weight, cq_id=0)
        ttnn.experimental.signal_tensor_prefetcher(device, signal_id)
        tt_out = case.linear()
        ttnn.synchronize_device(device)
        out_torch = ttnn.to_torch(tt_out)

    passing, msg = case.check(out_torch, 1)
    assert passing, f"the request read the weight before the signal released it: {msg}"


def test_tensor_prefetcher_signal_raised_before_wait_is_kept(device):
    """Signals raised before their waits are queued are kept, one per wait: both waits pass, and a
    signal on another id releases neither."""
    case = _TraceCase(device, seed_tag=b"signal_before_wait")
    signal_id = 5

    with tensor_prefetcher_session(device):
        for _ in range(2):
            ttnn.experimental.signal_tensor_prefetcher(device, signal_id, core=ttnn.CoreCoord(1, 1))
        ttnn.experimental.signal_tensor_prefetcher(device, signal_id + 1)
        ttnn.synchronize_device(device)
        for run in range(2):
            ttnn.experimental.queue_tensor_prefetcher_wait_for_signal(device, signal_id)
            tt_out = case.prefetch_and_linear()
            passing, msg = case.check(ttnn.to_torch(tt_out), 0)
            assert passing, f"run {run} after an early signal: {msg}"
        # Release the wait the stray signal on signal_id + 1 was meant for, so it pairs off.
        ttnn.experimental.queue_tensor_prefetcher_wait_for_signal(device, signal_id + 1)


def test_tensor_prefetcher_signal_wait_skipped_in_no_dispatch_capture(device):
    """A NO_DISPATCH graph capture launches no op, so no signal reaches the prefetcher, and it queues no
    wait either. A wait left behind would pair with the next real signal, and the next real wait would
    hold its request forever."""
    case = _TraceCase(device, seed_tag=b"signal_no_dispatch")
    signal_id = 3

    with tensor_prefetcher_session(device):
        ttnn.graph.begin_graph_capture(ttnn.graph.RunMode.NO_DISPATCH)
        ttnn.experimental.signal_tensor_prefetcher(device, signal_id)
        ttnn.experimental.queue_tensor_prefetcher_wait_for_signal(device, signal_id)
        ttnn.graph.end_graph_capture()

        ttnn.experimental.signal_tensor_prefetcher(device, signal_id)
        ttnn.experimental.queue_tensor_prefetcher_wait_for_signal(device, signal_id)
        tt_out = case.prefetch_and_linear()
        passing, msg = case.check(ttnn.to_torch(tt_out), 0)
        assert passing, msg


def test_tensor_prefetcher_signal_rejects_unknown_signal(device, expect_error):
    """Signal ids run [0, 8)."""
    with tensor_prefetcher_session(device):
        with expect_error(RuntimeError, "is out of range"):
            ttnn.experimental.queue_tensor_prefetcher_wait_for_signal(device, 8)
        with expect_error(RuntimeError, "is out of range"):
            ttnn.experimental.signal_tensor_prefetcher(device, 8)


def _streaming_gather_in0_setup(
    device,
    name,
    k_tiles_per_shard,
    n_tiles_per_receiver,
    recv_per_bank,
    dtype,
    distribution_strategy,
    out_subblock_w=None,
    stream_in1=True,
    num_global_cb_receivers=1,
    k_tiles=None,
    hop_cores=None,
    act_dtype=ttnn.bfloat16,
    ring_xs=None,
    ring_ys=None,
):
    """Weight, activation, program config and bank pairing for a gather-in0 matmul over a receiver ring.

    The ring is ``num_dram_banks`` columns by ``recv_per_bank`` rows, and ring position P sits at grid
    cell (P % ring_cols, P // ring_cols) for either distribution. ``ring_xs`` / ``ring_ys`` (ascending)
    move ring column c to grid column ``ring_xs[c]`` and ring row r to grid row ``ring_ys[r]``, which
    scatters the ring over a larger rectangle. One K-block is one in0 shard wide
    (``k_tiles_per_shard``) and one worker's output columns (``n_tiles_per_receiver``) across; that is
    one ``entry_size`` entry of the pipes. ``out_subblock_w`` defaults to one subblock across
    the worker's columns. ``k_tiles`` below ``k_tiles_per_shard * ring_size`` pads the last in0 shards,
    and the weight's per-receiver shard with them; ``hop_cores`` adds in0-only cores to the ring.
    ``act_dtype`` is the activation's dtype; ``dtype`` is the weight's. A ``distribution_strategy`` of
    None makes a legacy K-row-major (WIDTH_SHARDED) weight instead, which pairs each bank with a
    contiguous arc and cannot be padded.
    """
    num_dram_banks = device.dram_grid_size().x
    ring_size = num_dram_banks * recv_per_bank
    ring_cols = num_dram_banks
    ring_rows = recv_per_bank
    scattered = ring_xs is not None or ring_ys is not None
    ring_xs = list(range(ring_cols)) if ring_xs is None else ring_xs
    ring_ys = list(range(ring_rows)) if ring_ys is None else ring_ys
    if scattered:
        # One core per range, listed in ring order, which is also the row-major order the shards walk.
        receiver_cores = ttnn.CoreRangeSet([_core_range(x, y) for y in ring_ys for x in ring_xs])
    else:
        receiver_cores = ttnn.CoreRangeSet(
            {ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(ring_cols - 1, ring_rows - 1))}
        )

    M = ttnn.TILE_SIZE
    K_padded = k_tiles_per_shard * ring_size * ttnn.TILE_SIZE
    K = K_padded if k_tiles is None else k_tiles * ttnn.TILE_SIZE
    N = ring_size * n_tiles_per_receiver * ttnn.TILE_SIZE

    # Weight (B): receiver-contiguous ND-sharded (num_shards = ring_size); the shard distribution
    # (ROUND_ROBIN_1D strided / CONTIGUOUS_1D contiguous) is matched by the bank pairing below.
    torch.manual_seed(zlib.crc32(name.encode()))
    pt_weight = torch.randn(1, 1, K, N)
    krow_major = distribution_strategy is None
    assert not krow_major or K == K_padded, "a K-row-major bank shard holds exactly the weight's K"
    if krow_major:
        weight_mem_config = _krow_major_weight_memory_config(K, N, num_dram_banks)
    else:
        weight_mem_config = _recv_contig_weight_memory_config(
            K, N, num_dram_banks, ring_size, distribution_strategy, shard_k=K_padded
        )

    def make_weight(pt):
        return ttnn.as_tensor(pt, device=device, dtype=dtype, memory_config=weight_mem_config, layout=ttnn.TILE_LAYOUT)

    # Activation (A): width-sharded across the receiver grid; K split across the ring.
    pt_act = torch.randn(1, 1, M, K)
    act_mem_config = ttnn.create_sharded_memory_config(
        shape=(M, K_padded // ring_size),
        core_grid=receiver_cores,
        strategy=ttnn.ShardStrategy.WIDTH,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )

    def make_act(pt):
        return ttnn.from_torch(
            pt, device=device, dtype=act_dtype, layout=ttnn.TILE_LAYOUT, memory_config=act_mem_config
        )

    if K < K_padded:
        # Tensor creation zero-fills shard padding, which a matmul that read the padding would add
        # nothing from. Leave NaN there instead: fill each tensor's full padded shape with NaN at the
        # address the real one then takes, and copy the real one in from DRAM, which writes only its
        # logical tiles. Only skipping the padding then gives the right answer.
        weight_source = ttnn.from_torch(
            pt_weight, device=device, dtype=dtype, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )
        act_source = ttnn.from_torch(
            pt_act, device=device, dtype=act_dtype, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )
        poison_weight = make_weight(torch.full((1, 1, K_padded, N), float("nan")))
        poison_act = make_act(torch.full((1, 1, M, K_padded), float("nan")))
        poison_addrs = (poison_weight.buffer_address(), poison_act.buffer_address())
        ttnn.deallocate(poison_weight)
        ttnn.deallocate(poison_act)
        tt_weight = ttnn.to_memory_config(weight_source, weight_mem_config)
        tt_act = ttnn.to_memory_config(act_source, act_mem_config)
        assert (tt_weight.buffer_address(), tt_act.buffer_address()) == poison_addrs, "NaN padding did not land"
        # The copies' cached programs hold the receiver cores, and pipe rings come from the persistent
        # L1 arena, which refuses a core a live Program holds; the caller makes the pipes next.
        device.clear_program_cache()
    else:
        tt_weight = make_weight(pt_weight)
        tt_act = make_act(pt_act)

    program_config = ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
        compute_with_storage_grid_size=(ring_cols, ring_rows),
        in0_block_w=1,
        out_subblock_h=1,
        out_subblock_w=n_tiles_per_receiver if out_subblock_w is None else out_subblock_w,
        per_core_M=M // ttnn.TILE_SIZE,
        per_core_N=n_tiles_per_receiver,
        fuse_batch=True,
        fused_activation=None,
        mcast_in0=False,
        gather_in0=True,
        hop_cores=ttnn.CoreRangeSet([]) if hop_cores is None else hop_cores,
        num_global_cb_receivers=num_global_cb_receivers,
        untilize_out=False,
        stream_in1=stream_in1,
    )
    output_mem_config = ttnn.create_sharded_memory_config(
        shape=(M, N // ring_size),
        core_grid=receiver_cores,
        strategy=ttnn.ShardStrategy.WIDTH,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )
    contiguous = distribution_strategy != ttnn.ShardDistributionStrategy.ROUND_ROBIN_1D
    bank_to_receivers = [
        (bank, ttnn.CoreRangeSet([_core_range(ring_xs[r.start.x], ring_ys[r.start.y]) for r in receivers.ranges()]))
        for bank, receivers in _bank_to_receivers(contiguous, num_dram_banks, recv_per_bank, ring_cols)
    ]
    return {
        "single_sender": krow_major,
        "ring_size": ring_size,
        "pt_act": pt_act,
        "pt_weight": pt_weight,
        "tt_act": tt_act,
        "tt_weight": tt_weight,
        "bank_to_receivers": bank_to_receivers,
        "program_config": program_config,
        "output_mem_config": output_mem_config,
        "entry_size": k_tiles_per_shard * n_tiles_per_receiver * _bytes_per_tile(dtype),
    }


# ---------------------------------------------------------------------------
# Streaming recv-contig matmul (PCC vs torch.matmul)
# ---------------------------------------------------------------------------
# End-to-end PCC check of the streaming path: the prefetcher delivers each
# receiver's weight blocks in ring-rotated FIFO order (queue streaming=True) and
# the matmul consumes them block-by-block (program_config.stream_in1=True),
# starting before the whole tensor lands. This lets the pipe ring hold only a small
# live window (`window_blocks`) instead of the full ring_size blocks/receiver.
#
# Both receiver-contiguous topologies stream: ring position P always sits at grid cell
# (P % ring_cols, P // ring_cols), so the matmul's fixed row-major ring order maps each grid
# cell to column block P for either topology — only which DRAM bank feeds P differs (strided:
# P % num_banks; contiguous: P // recv_per_bank). ROUND_ROBIN_1D weight pairs with the strided
# bank arc, CONTIGUOUS_1D with the contiguous arc; identity rotation makes ring position P lead
# with K-block P in both. `window_blocks is None` exercises streaming at full depth; a window of 4
# a shrunken ring. Depths of 2 to 3 K-blocks are test_tensor_prefetcher_gather_in0_pipes'. The
# validator test covers byte-for-byte delivery parity; here we assert the streamed matmul output
# PCC-matches torch for both shard distributions.
@pytest.mark.parametrize(
    "distribution_strategy",
    [ttnn.ShardDistributionStrategy.ROUND_ROBIN_1D, ttnn.ShardDistributionStrategy.CONTIGUOUS_1D],
    ids=["strided", "contiguous"],
)
@pytest.mark.parametrize(
    "name,k_tiles_per_shard,n_tiles_per_receiver,recv_per_bank,dtype",
    [
        ("qkv_small_bf16", 1, 1, 2, ttnn.bfloat16),  # ring=16
        ("ff1_bf8", 2, 7, 8, ttnn.bfloat8_b),  # FF1 ring=64
        ("ring32_bf8", 2, 6, 4, ttnn.bfloat8_b),  # ring=32
    ],
    ids=["qkv_small_bf16", "ff1_bf8", "ring32_bf8"],
)
@pytest.mark.parametrize("window_blocks", [4, None], ids=["win4", "winfull"])
def test_tensor_prefetcher_streaming_matmul(
    device, name, k_tiles_per_shard, n_tiles_per_receiver, recv_per_bank, dtype, window_blocks, distribution_strategy
):
    setup = _streaming_gather_in0_setup(
        device,
        name,
        k_tiles_per_shard,
        n_tiles_per_receiver,
        recv_per_bank,
        dtype,
        distribution_strategy,
    )

    # ---- Shallow ring: window_blocks (or full ring_size) blocks/receiver ----
    blocks = window_blocks if window_blocks is not None else setup["ring_size"]
    _space, pipes = _make_tensor_prefetcher_pipes(device, setup["bank_to_receivers"], blocks * setup["entry_size"])
    compute_kernel_config = _hifi4_compute_kernel_config(device)

    # program_config.stream_in1 selects streaming, so prefetch_and_linear queues the
    # matching identity-rotation request (natural ring order) and runs the consuming
    # matmul itself -- the test never spells out the rotation table or block_count.
    with tensor_prefetcher_session(device):
        tt_out = ttnn.experimental.tensor_prefetcher_matmul.prefetch_and_linear(
            setup["tt_act"],
            setup["tt_weight"],
            prefetcher_pipes=pipes,
            program_config=setup["program_config"],
            memory_config=setup["output_mem_config"],
            compute_kernel_config=compute_kernel_config,
            dtype=ttnn.bfloat16,
        )

    out_torch = ttnn.to_torch(tt_out)
    expected = setup["pt_act"].float() @ setup["pt_weight"].float()
    pcc_threshold = 0.999 if dtype == ttnn.bfloat16 else 0.99
    passing, output_str = comp_pcc(expected, out_torch, pcc_threshold)
    logger.info(f"[{name} win={window_blocks} {distribution_strategy}] {output_str}")
    assert passing, f"[{name} win={window_blocks} {distribution_strategy}] PCC check failed: {output_str}"


# Weight layouts an mcast-in0 consumer accepts. The consumer sees the same per-receiver page stream
# either way -- recv-contig gives each receiver its own shard, while K-row-major divides a bank's shard
# into the requested K-blocks and slices each across that bank's receivers -- so every assertion below
# is layout-agnostic. The bank pairing has to match the shard distribution (shard index == ring
# position); ROUND_ROBIN_1D pairs strided, CONTIGUOUS_1D and K-row-major pair contiguous.
_MCAST_IN0_LAYOUTS = {
    "recv_contig_strided": ttnn.ShardDistributionStrategy.ROUND_ROBIN_1D,
    "recv_contig_contiguous": ttnn.ShardDistributionStrategy.CONTIGUOUS_1D,
    "krow_major": None,
}


def _mcast_in0_pipe_program_config(ring_cols, ring_rows, in0_block_w, per_core_N):
    """The mcast-in0 1D config the pipe tests run, parameterized by in1 K-block shape.

    ``in0_block_w * per_core_N`` tiles is one delivered pipe entry, so these two are what a
    block-size change varies.
    """
    return ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
        compute_with_storage_grid_size=(ring_cols, ring_rows),
        in0_block_w=in0_block_w,
        out_subblock_h=1,
        out_subblock_w=per_core_N,
        out_block_h=1,
        out_block_w=per_core_N,
        per_core_M=1,
        per_core_N=per_core_N,
        fuse_batch=True,
        fused_activation=None,
        mcast_in0=True,
        gather_in0=False,
        hop_cores=ttnn.CoreRangeSet([]),
        num_global_cb_receivers=ring_rows,
        untilize_out=False,
        stream_in1=False,
    )


def _mcast_in0_pipe_setup(device, weight_layout, per_core_N=1, dtype=ttnn.bfloat16, in0_block_w=1, num_pipe_banks=None):
    """Weight, activation, program config and bank pairing for the mcast-in0 pipe tests.

    block_count is K_tiles / in0_block_w, deliberately different from the receiver count, so a
    ring-derived block count would deliver the wrong pages rather than silently working. ``per_core_N``
    and ``in0_block_w`` together set how many tiles a delivered entry holds, which is one page of the
    in1 CB. A ``krow_major`` layout makes a legacy K-row-major weight, which needs one pipe per bank
    (``single_sender``). ``num_pipe_banks`` pairs only the first that many banks with receivers, and a
    K-row-major weight puts its shards on just those banks.
    """
    num_dram_banks = device.dram_grid_size().x
    num_pipe_banks = num_dram_banks if num_pipe_banks is None else num_pipe_banks
    recv_per_bank = 2
    receiver_count = num_pipe_banks * recv_per_bank
    ring_cols = num_pipe_banks
    ring_rows = recv_per_bank
    receiver_cores = ttnn.CoreRangeSet(
        {ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(ring_cols - 1, ring_rows - 1))}
    )

    M = ttnn.TILE_SIZE
    k_tiles = 2 * receiver_count
    K = k_tiles * ttnn.TILE_SIZE
    N = receiver_count * per_core_N * ttnn.TILE_SIZE
    block_count = k_tiles // in0_block_w

    torch.manual_seed(zlib.crc32(f"mcast_in0_pipes_{weight_layout}_{per_core_N}".encode()))
    pt_weight = torch.randn(1, 1, K, N)
    distribution_strategy = _MCAST_IN0_LAYOUTS[weight_layout]
    krow_major = distribution_strategy is None
    if krow_major:
        tt_weight = _make_krow_major_weight(device, pt_weight, num_dram_banks=num_pipe_banks, dtype=dtype)
    else:
        tt_weight = _make_recv_contig_weight(
            device,
            pt_weight,
            num_dram_banks=num_dram_banks,
            ring_size=receiver_count,
            dtype=dtype,
            distribution_strategy=distribution_strategy,
        )
    bank_to_receivers = _bank_to_receivers(
        distribution_strategy != ttnn.ShardDistributionStrategy.ROUND_ROBIN_1D, num_pipe_banks, recv_per_bank, ring_cols
    )

    pt_act = torch.randn(1, 1, M, K)
    act_mem_config = ttnn.create_sharded_memory_config(
        shape=(M, K // receiver_count),
        core_grid=receiver_cores,
        strategy=ttnn.ShardStrategy.WIDTH,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )
    tt_act = ttnn.from_torch(pt_act, device=device, dtype=dtype, layout=ttnn.TILE_LAYOUT, memory_config=act_mem_config)

    program_config = _mcast_in0_pipe_program_config(ring_cols, ring_rows, in0_block_w, per_core_N)
    output_mem_config = ttnn.create_sharded_memory_config(
        shape=(M, N // receiver_count),
        core_grid=receiver_cores,
        strategy=ttnn.ShardStrategy.WIDTH,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )
    entry_size = in0_block_w * program_config.per_core_N * _bytes_per_tile(dtype)
    return {
        "k_tiles": k_tiles,
        "receiver_count": receiver_count,
        "pt_act": pt_act,
        "pt_weight": pt_weight,
        "tt_act": tt_act,
        "tt_weight": tt_weight,
        "bank_to_receivers": bank_to_receivers,
        "program_config": program_config,
        "output_mem_config": output_mem_config,
        "entry_size": entry_size,
        "block_count": block_count,
        "num_dram_banks": num_dram_banks,
        "recv_per_bank": recv_per_bank,
        "ring_cols": ring_cols,
        # A K-row-major weight needs one pipe per bank.
        "single_sender": krow_major,
    }


def _linear_over_pipes(setup, pipes, weight=None):
    """The setup's ``ttnn.linear`` reading in1 from ``pipes``, over ``weight`` if given."""
    return ttnn.linear(
        setup["tt_act"],
        setup["tt_weight"] if weight is None else weight,
        program_config=setup["program_config"],
        memory_config=setup["output_mem_config"],
        prefetcher_pipes=pipes,
    )


def _prefetch_and_check_over_pipes(
    setup, pipes, expected, compute_kernel_config, label, pcc_threshold=0.999, program_config=None
):
    """Prefetch the setup's weight into ``pipes`` and run its matmul over them (``program_config``
    overrides the setup's), checking the output against ``expected``."""
    tt_out = ttnn.experimental.tensor_prefetcher_matmul.prefetch_and_linear(
        setup["tt_act"],
        setup["tt_weight"],
        prefetcher_pipes=pipes,
        program_config=setup["program_config"] if program_config is None else program_config,
        memory_config=setup["output_mem_config"],
        compute_kernel_config=compute_kernel_config,
        dtype=ttnn.bfloat16,
    )
    passing, output_str = comp_pcc(expected, ttnn.to_torch(tt_out), pcc_threshold)
    logger.info(f"[{label}] {output_str}")
    assert passing, f"{label} PCC failed: {output_str}"


def _prefetch_and_check_runs_over_pipes(device, setup, pipes, compute_kernel_config, label, runs, pcc_threshold=0.999):
    """``_prefetch_and_check_over_pipes`` ``runs`` times against the setup's torch matmul, every run
    after the first hitting the program cache."""
    expected = setup["pt_act"].float() @ setup["pt_weight"].float()
    cache_entries_after_first = None
    with tensor_prefetcher_session(device):
        for run in range(runs):
            _prefetch_and_check_over_pipes(
                setup, pipes, expected, compute_kernel_config, f"{label} run={run}", pcc_threshold=pcc_threshold
            )
            if run == 0:
                cache_entries_after_first = device.num_program_cache_entries()

    assert (
        device.num_program_cache_entries() == cache_entries_after_first
    ), f"{label}: a run after the first did not hit the program cache"


@pytest.mark.parametrize("weight_layout", list(_MCAST_IN0_LAYOUTS), ids=list(_MCAST_IN0_LAYOUTS))
@pytest.mark.parametrize(
    "ring_half_blocks,per_core_N",
    [(4, 2), (6, 1), (8, 2), (5, 1), (5, 2)],
    ids=["depth2_2tile", "depth3_1tile", "depth4_2tile", "depth2p5_1tile", "depth2p5_2tile"],
)
def test_tensor_prefetcher_mcast_in0_pipes(device, weight_layout, ring_half_blocks, per_core_N):
    """Mcast-in0 consuming in1 K-blocks from DRAM-sender PrefetcherPipes, on either DRAM weight layout.

    The in1 buffer is a relay over each pipe's ring, one K-block per entry, so compute reads the
    delivered K-blocks in place and addresses the tiles inside one. ``per_core_N`` > 1 puts several
    tiles side by side in an entry, which is what the unpacker's tile stride has to follow.
    ``ring_half_blocks`` is the ring depth in half K-blocks: a run streams 2 * receiver_count blocks
    through it, and depth 3 does not divide that, so the second run resumes mid-ring. Depth 2.5 is not
    a whole number of K-blocks (nor, at one tile per block, of tiles): the pipe uses two K-blocks of it
    and skips the trailing half block at every wrap.
    """
    dtype = ttnn.bfloat16
    setup = _mcast_in0_pipe_setup(device, weight_layout, per_core_N=per_core_N, dtype=dtype)
    # block_count comes from K / in0_block_w, not from the ring, so it must not coincide with the
    # receiver count or the two would be indistinguishable in the assertion below.
    assert setup["block_count"] != setup["receiver_count"]

    # Before any matmul runs on the receiver grid: pipe rings come from the persistent L1 arena,
    # which refuses a core that a live Program (one a program-cache hit keeps alive) has sealed.
    _space, pipes = _make_tensor_prefetcher_pipes(
        device,
        setup["bank_to_receivers"],
        setup["entry_size"] * ring_half_blocks // 2,
        single_sender=setup["single_sender"],
    )

    compute_kernel_config = _hifi4_compute_kernel_config(device)
    expected = setup["pt_act"].float() @ setup["pt_weight"].float()

    cache_entries_after_first = None
    with tensor_prefetcher_session(device):
        assert (
            ttnn.experimental.tensor_prefetcher_block_count_for_matmul_1d(
                setup["program_config"], setup["tt_weight"], prefetcher_pipes=pipes
            )
            == setup["block_count"]
        )
        for run in range(2):
            _prefetch_and_check_over_pipes(
                setup,
                pipes,
                expected,
                compute_kernel_config,
                f"mcast_in0_pipes {weight_layout} half_blocks={ring_half_blocks} per_core_N={per_core_N} run={run}",
            )
            if run == 0:
                cache_entries_after_first = device.num_program_cache_entries()

    # The second run must reuse the cached program: the pipes are the same objects, so the program
    # built against them still applies.
    assert (
        device.num_program_cache_entries() == cache_entries_after_first
    ), "second mcast_in0 pipes invocation did not hit the program cache"


def test_tensor_prefetcher_mcast_in0_pipes_rejects_krow_major_weight_over_split_banks(device, expect_error):
    """One read of a K-row-major bank shard feeds every receiver of the bank, so pipes that split a
    bank's receivers across its two senders cannot deliver it."""
    setup = _mcast_in0_pipe_setup(device, "krow_major")
    _space, pipes = _make_tensor_prefetcher_pipes(device, setup["bank_to_receivers"], 2 * setup["entry_size"])
    with expect_error(RuntimeError, "needs one sender per DRAM bank"):
        _linear_over_pipes(setup, pipes)


def test_tensor_prefetcher_mcast_in0_pipes_rejects_ring_without_lookahead(device, expect_error):
    """The reader publishes one block while the previous one drains, so one block of ring deadlocks."""
    setup = _mcast_in0_pipe_setup(device, "recv_contig_contiguous")
    _space, pipes = _make_tensor_prefetcher_pipes(device, setup["bank_to_receivers"], setup["entry_size"])
    with expect_error(RuntimeError, "at least 2 in1 K-blocks"):
        _linear_over_pipes(setup, pipes)


def test_tensor_prefetcher_mcast_in0_pipes_rejects_bank_pairing_of_other_distribution(device, expect_error):
    """Pipes paired for CONTIGUOUS_1D cover the same workers a ROUND_ROBIN_1D weight needs, but send
    each worker another worker's shard, which would permute the output columns."""
    setup = _mcast_in0_pipe_setup(device, "recv_contig_strided")
    contiguous_pairing = _bank_to_receivers(True, setup["num_dram_banks"], setup["recv_per_bank"], setup["ring_cols"])
    _space, pipes = _make_tensor_prefetcher_pipes(device, contiguous_pairing, 2 * setup["entry_size"])
    with expect_error(RuntimeError, "Pair each bank with the workers whose shards it holds"):
        _linear_over_pipes(setup, pipes)


def test_tensor_prefetcher_mcast_in0_pipes_pairs_krow_major_weight_on_wider_grid(device, expect_error):
    """A K-row-major weight's DRAM grid can name more banks than it has shards, and only the first banks
    hold one. The pairing check divides the workers among the 2 banks holding a shard, not the 7 or 8 the
    grid names, and so rejects pipes that swap those two banks' receivers. The Tensor prefetcher serves
    K-row-major pipes only when they cover every bank, so a correct pairing here would launch a matmul
    nothing feeds."""
    setup = _mcast_in0_pipe_setup(device, "krow_major", num_pipe_banks=2)
    K, N = setup["pt_weight"].shape[-2:]
    wide_grid = ttnn.CoreRangeSet(
        {ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(setup["num_dram_banks"] - 1, 0))}
    )
    weight = ttnn.as_tensor(
        setup["pt_weight"],
        device=device,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.WIDTH_SHARDED,
            ttnn.BufferType.DRAM,
            ttnn.ShardSpec(wide_grid, [K, N // 2], ttnn.ShardOrientation.ROW_MAJOR),
        ),
    )
    (bank0, receivers0), (bank1, receivers1) = setup["bank_to_receivers"]
    _space, pipes = _make_tensor_prefetcher_pipes(
        device, [(bank0, receivers1), (bank1, receivers0)], 2 * setup["entry_size"], single_sender=True
    )
    with expect_error(RuntimeError, "Pair each bank with the workers whose shards it holds"):
        _linear_over_pipes(setup, pipes, weight=weight)


def test_tensor_prefetcher_mcast_in0_pipes_rejects_non_1d_program_config(device, expect_error):
    """Only the 1D mcast factory reads in1 from the pipes; any other config would leave them undrained."""
    setup = _mcast_in0_pipe_setup(device, "recv_contig_contiguous")
    _space, pipes = _make_tensor_prefetcher_pipes(device, setup["bank_to_receivers"], 2 * setup["entry_size"])
    # A 2D grid over the same workers that covers N; the output is interleaved because the output
    # tensor is allocated from the program config before validation runs.
    program_config_2d = ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
        compute_with_storage_grid_size=(setup["ring_cols"], setup["recv_per_bank"]),
        in0_block_w=1,
        out_subblock_h=1,
        out_subblock_w=1,
        per_core_M=1,
        per_core_N=setup["receiver_count"] // setup["ring_cols"],
        transpose_mcast=False,
        fused_activation=None,
    )
    with expect_error(RuntimeError, "prefetcher_pipes delivery is supported only for"):
        ttnn.linear(
            setup["tt_act"],
            setup["tt_weight"],
            program_config=program_config_2d,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            prefetcher_pipes=pipes,
        )


@pytest.mark.parametrize("ring_narrow_blocks", [6, 5], ids=["ring_divides_both", "ring_gap_for_wide"])
def test_tensor_prefetcher_mcast_in0_pipes_block_size_change(device, ring_narrow_blocks):
    """Two matmuls with different in1 K-block sizes, back to back on one pipe set.

    The ring is fixed when the pipes are created; each matmul Attaches at its own K-block size, so
    the receivers resize onto that grid and the DRAM sender snaps its derived write cursor to match
    before delivering. The ring does not divide the weight, so the second matmul starts from a
    mid-ring cursor rather than from the ring base. A ring of five narrow blocks is two and a half
    wide ones, so the wide matmul also skips a trailing gap at every wrap.

    The pair runs twice so each config's second invocation has to hit the program cache.
    """
    dtype = ttnn.bfloat16
    narrow = _mcast_in0_pipe_setup(device, "recv_contig_contiguous", dtype=dtype, in0_block_w=1)
    wide_block_bytes = 2 * narrow["entry_size"]
    wide_program_config = _mcast_in0_pipe_program_config(
        narrow["ring_cols"], narrow["recv_per_bank"], in0_block_w=2, per_core_N=1
    )

    # At least two of the wider block, and not a divisor of the per-receiver weight -- so a matmul
    # leaves the cursor mid-ring for the next one.
    ring_size = ring_narrow_blocks * narrow["entry_size"]
    assert ring_size >= 2 * wide_block_bytes
    _space, pipes = _make_tensor_prefetcher_pipes(device, narrow["bank_to_receivers"], ring_size)
    weight_bytes_per_receiver = narrow["k_tiles"] * _bytes_per_tile(dtype)
    assert weight_bytes_per_receiver % ring_size != 0

    compute_kernel_config = _hifi4_compute_kernel_config(device)
    expected = narrow["pt_act"].float() @ narrow["pt_weight"].float()

    cache_entries_after_first = None
    with tensor_prefetcher_session(device):
        for run in range(2):
            for label, program_config in (("narrow", narrow["program_config"]), ("wide", wide_program_config)):
                _prefetch_and_check_over_pipes(
                    narrow,
                    pipes,
                    expected,
                    compute_kernel_config,
                    f"mcast_in0_pipes block_size_change {label} run={run}",
                    program_config=program_config,
                )
            if run == 0:
                cache_entries_after_first = device.num_program_cache_entries()

    assert (
        device.num_program_cache_entries() == cache_entries_after_first
    ), "second pass over the two block sizes did not hit the program cache"


# ---------------------------------------------------------------------------
# Gather-in0 over PrefetcherPipes
# ---------------------------------------------------------------------------
# The prefetcher streams each worker its in1 K-blocks in ring order (identity rotation), and the
# matmul consumes them through a relay over the pipe ring as they land, keeping one K-block of
# lookahead. With stream_in1=False they arrive in K order instead, into a ring that holds the whole
# layer.


def _lofi_compute_kernel_config(device):
    """LoFi without fp32 accumulation: the partials take the output's format and share its L1."""
    return ttnn.init_device_compute_kernel_config(
        device.arch(),
        math_fidelity=ttnn.MathFidelity.LoFi,
        math_approx_mode=False,
        fp32_dest_acc_en=False,
        packer_l1_acc=False,
    )


@pytest.mark.parametrize(
    "distribution_strategy",
    [ttnn.ShardDistributionStrategy.ROUND_ROBIN_1D, ttnn.ShardDistributionStrategy.CONTIGUOUS_1D],
    ids=["strided", "contiguous"],
)
@pytest.mark.parametrize(
    "name,k_tiles_per_shard,n_tiles_per_receiver,recv_per_bank,dtype,out_subblock_w,hifi4",
    [
        ("qkv_small_bf16", 1, 1, 2, ttnn.bfloat16, None, True),
        ("ff1_bf8", 2, 7, 8, ttnn.bfloat8_b, None, True),
        ("ring32_bf8", 2, 6, 4, ttnn.bfloat8_b, None, True),
        # Three output subblocks: the partials spill between K-blocks (packer L1 accumulation with
        # HiFi4, a reload into DEST without it).
        ("ring32_bf8_spill", 2, 6, 4, ttnn.bfloat8_b, 2, True),
        ("ring32_bf16_spill_lofi", 2, 6, 4, ttnn.bfloat16, 2, False),
    ],
    ids=["qkv_small_bf16", "ff1_bf8", "ring32_bf8", "ring32_bf8_spill", "ring32_bf16_spill_lofi"],
)
@pytest.mark.parametrize("ring_half_blocks", [4, 5, 6], ids=["depth2", "depth2p5", "depth3"])
def test_tensor_prefetcher_gather_in0_pipes(
    device,
    name,
    k_tiles_per_shard,
    n_tiles_per_receiver,
    recv_per_bank,
    dtype,
    out_subblock_w,
    hifi4,
    ring_half_blocks,
    distribution_strategy,
):
    """Streaming gather-in0 consuming in1 K-blocks from DRAM-sender PrefetcherPipes.

    ``ring_half_blocks`` is the ring depth in half K-blocks. A run streams ring_size K-blocks, several
    times the ring, which depth 3 does not divide, so the second run resumes mid-ring; depth 2.5 is not
    a whole number of K-blocks, so the pipe skips the trailing half block at every wrap.
    """
    setup = _streaming_gather_in0_setup(
        device,
        name,
        k_tiles_per_shard,
        n_tiles_per_receiver,
        recv_per_bank,
        dtype,
        distribution_strategy,
        out_subblock_w=out_subblock_w,
    )
    # Before any matmul runs on the receiver grid: pipe rings come from the persistent L1 arena,
    # which refuses a core that a live Program (one a program-cache hit keeps alive) has sealed.
    _space, pipes = _make_tensor_prefetcher_pipes(
        device, setup["bank_to_receivers"], setup["entry_size"] * ring_half_blocks // 2
    )

    compute_kernel_config = _hifi4_compute_kernel_config(device) if hifi4 else _lofi_compute_kernel_config(device)
    expected = setup["pt_act"].float() @ setup["pt_weight"].float()
    pcc_threshold = 0.999 if dtype == ttnn.bfloat16 else 0.99

    cache_entries_after_first = None
    with tensor_prefetcher_session(device):
        assert (
            ttnn.experimental.tensor_prefetcher_block_count_for_matmul_1d(
                setup["program_config"], setup["tt_weight"], prefetcher_pipes=pipes
            )
            == setup["ring_size"]
        )
        for run in range(2):
            # program_config.stream_in1 makes prefetch_and_linear queue the identity rotation, so
            # each worker's pipe leads with the K-block of its own in0 shard.
            _prefetch_and_check_over_pipes(
                setup,
                pipes,
                expected,
                compute_kernel_config,
                f"gather_in0_pipes {name} {distribution_strategy} half_blocks={ring_half_blocks} run={run}",
                pcc_threshold=pcc_threshold,
            )
            if run == 0:
                cache_entries_after_first = device.num_program_cache_entries()

    assert (
        device.num_program_cache_entries() == cache_entries_after_first
    ), "second gather_in0 pipes invocation did not hit the program cache"


def _hop_cores(device, num_hops, x=None):
    """``num_hops`` single cores in grid column ``x`` (by default the column right of the ring), one per
    row from the top."""
    x = device.dram_grid_size().x if x is None else x
    return ttnn.CoreRangeSet({_core_range(x, y) for y in range(num_hops)})


@pytest.mark.parametrize(
    "stream_in1,num_hops,k_tiles_short,act_dtype",
    [
        (False, 0, 0, ttnn.bfloat16),
        (True, 1, 0, ttnn.bfloat16),
        (False, 2, 0, ttnn.bfloat16),
        (True, 0, 3, ttnn.bfloat16),
        (False, 2, 3, ttnn.bfloat16),
        (True, 2, 0, ttnn.float32),
    ],
    ids=["k_order", "hop1", "hop2_k_order", "padded", "padded_hop2_k_order", "hop2_fp32_act"],
)
def test_tensor_prefetcher_gather_in0_pipes_ring_shapes(device, stream_in1, num_hops, k_tiles_short, act_dtype):
    """Gather-in0 over Tensor-prefetcher pipes with the ring shapes beyond the plain one.

    ``stream_in1=False`` delivers each worker its K-blocks in K order rather than ring order, into a
    ring that holds the whole layer and a K-block and a half more, so the second layer starts mid-ring.
    Hop cores carry the ring's link from its first worker round to its last. ``k_tiles_short`` takes
    that many tiles off K, so the last shard is empty and the one before it short, and the weight's
    per-receiver shard is padded to whole K-blocks. A Float32 activation under 32-bit DEST needs an
    unpack mode for in2 on every core that binds it, the hop cores' sink included. Each runs twice, the
    second hitting the program cache.
    """
    k_tiles_per_shard, recv_per_bank = 2, 2
    ring_size = device.dram_grid_size().x * recv_per_bank
    setup = _streaming_gather_in0_setup(
        device,
        f"ring_shapes_{stream_in1}_{num_hops}_{k_tiles_short}",
        k_tiles_per_shard,
        2,
        recv_per_bank,
        ttnn.bfloat16,
        ttnn.ShardDistributionStrategy.CONTIGUOUS_1D,
        stream_in1=stream_in1,
        k_tiles=k_tiles_per_shard * ring_size - k_tiles_short,
        hop_cores=_hop_cores(device, num_hops) if num_hops else None,
        act_dtype=act_dtype,
    )
    ring_half_blocks = 4 if stream_in1 else 2 * ring_size + 3
    _space, pipes = _make_tensor_prefetcher_pipes(
        device, setup["bank_to_receivers"], setup["entry_size"] * ring_half_blocks // 2
    )

    _prefetch_and_check_runs_over_pipes(
        device,
        setup,
        pipes,
        _hifi4_compute_kernel_config(device),
        f"gather_in0_pipes_ring_shapes stream_in1={stream_in1} hops={num_hops} k_tiles_short={k_tiles_short} "
        f"act_dtype={act_dtype}",
        runs=2,
    )


def _scattered_ring(device, recv_per_bank):
    """Grid columns and rows for a ring scattered over a larger rectangle: the middle grid column is
    skipped, and the ring's rows are one grid row apart. Returns (ring_xs, ring_ys, gap_x)."""
    ring_cols = device.dram_grid_size().x
    gap_x = ring_cols // 2
    return [x for x in range(ring_cols + 1) if x != gap_x], [2 * r for r in range(recv_per_bank)], gap_x


@pytest.mark.parametrize(
    "distribution_strategy",
    [ttnn.ShardDistributionStrategy.ROUND_ROBIN_1D, ttnn.ShardDistributionStrategy.CONTIGUOUS_1D],
    ids=["strided", "contiguous"],
)
@pytest.mark.parametrize(
    "stream_in1,num_hops", [(True, 0), (False, 0), (True, 2)], ids=["ring_order", "k_order", "hop2"]
)
def test_tensor_prefetcher_gather_in0_pipes_scattered_ring(device, stream_in1, num_hops, distribution_strategy):
    """Gather-in0 over Tensor-prefetcher pipes on a ring scattered over a larger rectangle. The
    workers' kernels run on the rectangle, and on the cores between the ring's columns and rows they
    are idle. Hop cores in the skipped column run their own kernels, so the rectangle leaves them out.
    """
    recv_per_bank = 2
    ring_xs, ring_ys, gap_x = _scattered_ring(device, recv_per_bank)
    ring_size = device.dram_grid_size().x * recv_per_bank
    setup = _streaming_gather_in0_setup(
        device,
        f"scattered_{stream_in1}_{num_hops}",
        2,
        2,
        recv_per_bank,
        ttnn.bfloat16,
        distribution_strategy,
        stream_in1=stream_in1,
        hop_cores=_hop_cores(device, num_hops, x=gap_x) if num_hops else None,
        ring_xs=ring_xs,
        ring_ys=ring_ys,
    )
    ring_half_blocks = 4 if stream_in1 else 2 * ring_size + 3
    _space, pipes = _make_tensor_prefetcher_pipes(
        device, setup["bank_to_receivers"], setup["entry_size"] * ring_half_blocks // 2
    )

    _prefetch_and_check_runs_over_pipes(
        device,
        setup,
        pipes,
        _hifi4_compute_kernel_config(device),
        f"gather_in0_pipes_scattered_ring stream_in1={stream_in1} hops={num_hops} {distribution_strategy}",
        runs=2,
    )


def _one_core_per_range(cells):
    """The (x, y) cells as a CoreRangeSet of one core per range, row-major."""
    return ttnn.CoreRangeSet([_core_range(x, y) for x, y in sorted(cells, key=lambda cell: (cell[1], cell[0]))])


def _scattered_ring_sub_devices(device, shape, ring_xs, ring_ys, gap_x):
    """Each sub-device's Tensix cores for ``shape``, the one holding the ring first. See
    test_tensor_prefetcher_gather_in0_pipes_scattered_ring_sub_device_shapes."""
    grid = device.compute_with_storage_grid_size()
    cells = {(x, y) for y in range(grid.y) for x in range(grid.x)}
    ring = {(x, y) for y in ring_ys for x in ring_xs}
    if shape == "split":
        return [
            ttnn.CoreRangeSet(
                [
                    ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gap_x - 1, grid.y - 1)),
                    ttnn.CoreRange(ttnn.CoreCoord(gap_x + 1, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1)),
                ]
            )
        ]
    if shape == "hole":
        hole_y = ring_ys[0] + 1
        hole = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(gap_x - 1, hole_y), ttnn.CoreCoord(gap_x + 1, hole_y))])
        grid_cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))])
        return [grid_cores.subtract(hole), hole]
    if shape == "ring_only":
        return [_one_core_per_range(ring), _one_core_per_range(cells - ring)]
    if shape == "checkerboard":
        ours = ring | {(x, y) for x, y in cells if (x + y) % 2 == 0}
        return [_one_core_per_range(ours), _one_core_per_range(cells - ours)]
    assert shape == "per_core", shape
    return [_one_core_per_range(cells)]


@contextlib.contextmanager
def _loaded_sub_device_manager(device, sub_device_cores):
    """A sub-device manager with one sub-device per CoreRangeSet of ``sub_device_cores``, loaded while
    the body runs."""
    manager = device.create_sub_device_manager([ttnn.SubDevice([cores]) for cores in sub_device_cores], 0)
    device.load_sub_device_manager(manager)
    try:
        yield
    finally:
        device.clear_loaded_sub_device_manager()
        device.remove_sub_device_manager(manager)


@skip_for_slow_dispatch("sub-device managers need fast dispatch")
@pytest.mark.parametrize("shape", ["split", "hole", "ring_only", "checkerboard", "per_core"])
def test_tensor_prefetcher_gather_in0_pipes_scattered_ring_sub_device_shapes(device, shape):
    """A scattered ring on a sub-device that is not one rectangle. The workers' kernels run on boxes
    around the ring that stay inside its sub-device: ``split`` is two rectangles, one each side of the
    ring's skipped column, which no sub-device holds; ``hole`` gives a second sub-device the cores
    around that column between the ring's rows; ``ring_only`` gives it every core but the ring's, and
    ``checkerboard`` every other one. ``per_core`` is the whole grid written one core per range, so
    the kernels still run on the ring's bounding box. A box outside the sub-device would put the matmul
    on cores of no sub-device or of two, which dispatch refuses. The matmul names no sub-device; it runs
    on the one holding its cores."""
    recv_per_bank = 2
    ring_xs, ring_ys, gap_x = _scattered_ring(device, recv_per_bank)
    with _loaded_sub_device_manager(device, _scattered_ring_sub_devices(device, shape, ring_xs, ring_ys, gap_x)):
        setup = _streaming_gather_in0_setup(
            device,
            f"scattered_sub_device_{shape}",
            2,
            2,
            recv_per_bank,
            ttnn.bfloat16,
            ttnn.ShardDistributionStrategy.CONTIGUOUS_1D,
            ring_xs=ring_xs,
            ring_ys=ring_ys,
        )
        _space, pipes = _make_tensor_prefetcher_pipes(device, setup["bank_to_receivers"], setup["entry_size"] * 2)
        _prefetch_and_check_runs_over_pipes(
            device,
            setup,
            pipes,
            _hifi4_compute_kernel_config(device),
            f"gather_in0_pipes_scattered_ring_sub_device_shapes {shape}",
            runs=2,
        )
        del pipes, _space, setup


@skip_for_slow_dispatch("sub-device managers need fast dispatch")
def test_tensor_prefetcher_gather_in0_pipes_scattered_ring_sub_device_manager_switch(device):
    """The same scattered-ring matmul with no sub-device manager loaded, where its kernels run on the
    ring's bounding box, then under a manager that gives every core but the ring's to a second
    sub-device. The second must not reuse the first's program, whose box would straddle the two."""
    recv_per_bank = 2
    ring_xs, ring_ys, gap_x = _scattered_ring(device, recv_per_bank)
    setup = _streaming_gather_in0_setup(
        device,
        "scattered_sub_device_manager_switch",
        2,
        2,
        recv_per_bank,
        ttnn.bfloat16,
        ttnn.ShardDistributionStrategy.CONTIGUOUS_1D,
        ring_xs=ring_xs,
        ring_ys=ring_ys,
    )
    _space, pipes = _make_tensor_prefetcher_pipes(device, setup["bank_to_receivers"], setup["entry_size"] * 2)
    label = "gather_in0_pipes_scattered_ring_sub_device_manager_switch"
    compute_kernel_config = _hifi4_compute_kernel_config(device)
    _prefetch_and_check_runs_over_pipes(device, setup, pipes, compute_kernel_config, f"{label} no manager", runs=1)
    with _loaded_sub_device_manager(device, _scattered_ring_sub_devices(device, "ring_only", ring_xs, ring_ys, gap_x)):
        _prefetch_and_check_runs_over_pipes(device, setup, pipes, compute_kernel_config, f"{label} ring_only", runs=2)


@pytest.mark.parametrize(
    "distribution_strategy",
    [ttnn.ShardDistributionStrategy.ROUND_ROBIN_1D, ttnn.ShardDistributionStrategy.CONTIGUOUS_1D],
    ids=["strided", "contiguous"],
)
@pytest.mark.parametrize(
    "name,k_tiles_per_shard,n_tiles_per_receiver,dtype,out_subblock_w,hifi4",
    [
        ("qkv_small_bf16", 1, 1, ttnn.bfloat16, None, True),
        # Three output subblocks: the partials spill between K-blocks (packer L1 accumulation with
        # HiFi4, a reload into DEST without it).
        ("spill_bf8", 2, 6, ttnn.bfloat8_b, 2, True),
        ("spill_bf16_lofi", 2, 6, ttnn.bfloat16, 2, False),
    ],
    ids=["qkv_small_bf16", "spill_bf8", "spill_bf16_lofi"],
)
@pytest.mark.parametrize(
    "extra_half_blocks",
    [0, 7, None],
    ids=["one_layer", "layer_plus_3p5", "layer_and_a_half_plus_half"],
)
def test_tensor_prefetcher_gather_in0_pipes_k_order(
    device,
    name,
    k_tiles_per_shard,
    n_tiles_per_receiver,
    dtype,
    out_subblock_w,
    hifi4,
    extra_half_blocks,
    distribution_strategy,
):
    """Gather-in0 over Tensor-prefetcher pipes with ``stream_in1=False``: each worker's K-blocks arrive
    in K order, and the ring holds the whole layer while the worker walks it in ring order from its
    own K-block, stepping over the rest of the ring to come back round to the layer's first.

    ``extra_half_blocks`` is how many half K-blocks the ring holds beyond one layer (None: half a layer
    and half a K-block). Three runs move the layer round the ring. With exactly one layer every run
    fills the whole ring; with more, the later layers start mid-ring and straddle the ring's end at a
    different K-block each run, skipping the trailing half block there, so a worker's walk can cross
    the end of the ring as well as come back round from the layer's last K-block.
    """
    recv_per_bank = 2
    ring_size = device.dram_grid_size().x * recv_per_bank
    setup = _streaming_gather_in0_setup(
        device,
        name,
        k_tiles_per_shard,
        n_tiles_per_receiver,
        recv_per_bank,
        dtype,
        distribution_strategy,
        out_subblock_w=out_subblock_w,
        stream_in1=False,
    )
    ring_half_blocks = 2 * ring_size + (ring_size + 1 if extra_half_blocks is None else extra_half_blocks)
    _space, pipes = _make_tensor_prefetcher_pipes(
        device, setup["bank_to_receivers"], setup["entry_size"] * ring_half_blocks // 2
    )

    _prefetch_and_check_runs_over_pipes(
        device,
        setup,
        pipes,
        _hifi4_compute_kernel_config(device) if hifi4 else _lofi_compute_kernel_config(device),
        f"gather_in0_pipes_k_order {name} {distribution_strategy} half_blocks={ring_half_blocks}",
        runs=3,
        pcc_threshold=0.999 if dtype == ttnn.bfloat16 else 0.99,
    )


def test_tensor_prefetcher_gather_in0_pipes_rejects_k_order_short_ring(device, expect_error):
    """With stream_in1=False the K-blocks arrive in K order and each worker reads them in ring order, so
    the ring has to hold the whole layer; a ring one K-block short is rejected."""
    setup = _streaming_gather_in0_setup(
        device, "qkv_small_bf16", 1, 1, 2, ttnn.bfloat16, ttnn.ShardDistributionStrategy.CONTIGUOUS_1D, stream_in1=False
    )
    _space, pipes = _make_tensor_prefetcher_pipes(
        device, setup["bank_to_receivers"], (setup["ring_size"] - 1) * setup["entry_size"]
    )
    with expect_error(RuntimeError, "the pipe ring has to hold the whole layer"):
        _linear_over_pipes(setup, pipes)


def test_tensor_prefetcher_gather_in0_pipes_rejects_unpadded_slab(device, expect_error):
    """The Tensor prefetcher cuts each receiver's slab into ring_size equal K-blocks, so a ring whose
    last in0 shards are padded needs the slab padded to match. A slab only as deep as K is rejected."""
    k_tiles_per_shard, recv_per_bank = 2, 2
    ring_size = device.dram_grid_size().x * recv_per_bank
    setup = _streaming_gather_in0_setup(
        device,
        "qkv_small_bf16",
        k_tiles_per_shard,
        1,
        recv_per_bank,
        ttnn.bfloat16,
        ttnn.ShardDistributionStrategy.CONTIGUOUS_1D,
        k_tiles=k_tiles_per_shard * ring_size - 1,
    )
    unpadded_weight = _make_recv_contig_weight(
        device,
        setup["pt_weight"],
        num_dram_banks=device.dram_grid_size().x,
        ring_size=ring_size,
        dtype=ttnn.bfloat16,
        distribution_strategy=ttnn.ShardDistributionStrategy.CONTIGUOUS_1D,
    )
    _space, pipes = _make_tensor_prefetcher_pipes(device, setup["bank_to_receivers"], 2 * setup["entry_size"])
    with expect_error(RuntimeError, "Give the weight's NdShardSpec a K of"):
        _linear_over_pipes(setup, pipes, weight=unpadded_weight)


def test_tensor_prefetcher_gather_in0_pipes_rejects_krow_major_weight_on_padded_ring(device, expect_error):
    """A legacy K-row-major weight's bank shard holds exactly its K, so it cannot be padded to match a ring
    whose last in0 shards are padded. K is one tile per ring position, so K still divides into ring_size
    K-blocks, but they are one tile deep and the matmul reads two-tile in0 shards."""
    k_tiles_per_shard, recv_per_bank = 2, 2
    num_dram_banks = device.dram_grid_size().x
    ring_size = num_dram_banks * recv_per_bank
    setup = _streaming_gather_in0_setup(
        device,
        "qkv_small_bf16",
        k_tiles_per_shard,
        1,
        recv_per_bank,
        ttnn.bfloat16,
        ttnn.ShardDistributionStrategy.CONTIGUOUS_1D,
        stream_in1=False,
        k_tiles=ring_size,
    )
    krow_major_weight = _make_krow_major_weight(device, setup["pt_weight"], num_dram_banks, ttnn.bfloat16)
    _space, pipes = _make_tensor_prefetcher_pipes(
        device, setup["bank_to_receivers"], ring_size * setup["entry_size"], single_sender=True
    )
    with expect_error(RuntimeError, "cannot be padded to fill the ring"):
        _linear_over_pipes(setup, pipes, weight=krow_major_weight)


def test_prefetch_and_linear_rejects_global_cb_before_queuing(device, expect_error):
    """ttnn.linear rejects a global_cb beside prefetcher_pipes, but a request queued ahead of it would never
    be consumed and Stop would wait on its acks, so prefetch_and_linear rejects the global_cb first."""
    recv_per_bank = 2
    setup = _streaming_gather_in0_setup(
        device, "qkv_small_bf16", 1, 1, recv_per_bank, ttnn.bfloat16, ttnn.ShardDistributionStrategy.CONTIGUOUS_1D
    )
    _space, pipes = _make_tensor_prefetcher_pipes(device, setup["bank_to_receivers"], 2 * setup["entry_size"])
    # A worker sender in the row below the ring, feeding the ring's cores.
    ring = setup["tt_act"].memory_config().shard_spec.grid
    gcb = ttnn.create_global_circular_buffer(
        device, [(ttnn.CoreCoord(0, recv_per_bank), ring)], 2 * setup["entry_size"]
    )
    with tensor_prefetcher_session(device):
        with expect_error(ValueError, "does not take a global_cb"):
            ttnn.experimental.tensor_prefetcher_matmul.prefetch_and_linear(
                setup["tt_act"],
                setup["tt_weight"],
                prefetcher_pipes=pipes,
                program_config=setup["program_config"],
                memory_config=setup["output_mem_config"],
                global_cb=gcb,
            )


def test_tensor_prefetcher_gather_in0_pipes_rejects_ring_without_lookahead(device, expect_error):
    """The reader publishes one K-block while the previous one drains, so one block of ring deadlocks."""
    setup = _streaming_gather_in0_setup(
        device, "qkv_small_bf16", 1, 1, 2, ttnn.bfloat16, ttnn.ShardDistributionStrategy.CONTIGUOUS_1D
    )
    _space, pipes = _make_tensor_prefetcher_pipes(device, setup["bank_to_receivers"], setup["entry_size"])
    with expect_error(RuntimeError, "at least 2 in1 K-blocks"):
        _linear_over_pipes(setup, pipes)


def test_tensor_prefetcher_gather_in0_pipes_rejects_output_off_the_ring(device, expect_error):
    """Ring worker i writes output block i in place, into its own output shard, so output shard i has to
    sit on the core holding activation shard i. Column-major output shards over the activation's own
    grid cover the right cores in the wrong order."""
    setup = _streaming_gather_in0_setup(
        device, "qkv_small_bf16", 1, 1, 2, ttnn.bfloat16, ttnn.ShardDistributionStrategy.CONTIGUOUS_1D
    )
    out_shard_spec = setup["output_mem_config"].shard_spec
    setup["output_mem_config"] = ttnn.create_sharded_memory_config(
        shape=tuple(out_shard_spec.shape),
        core_grid=out_shard_spec.grid,
        strategy=ttnn.ShardStrategy.WIDTH,
        orientation=ttnn.ShardOrientation.COL_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )
    _space, pipes = _make_tensor_prefetcher_pipes(device, setup["bank_to_receivers"], 2 * setup["entry_size"])
    with expect_error(RuntimeError, "Shard the output over the activation's shard grid, in the same order"):
        _linear_over_pipes(setup, pipes)


def test_tensor_prefetcher_gather_in0_pipes_rejects_workers_short_of_N(device, expect_error):
    """Each ring worker computes per_core_N output columns, so a per_core_N narrower than the weight's
    N per worker would leave the last columns uncomputed."""
    setup = _streaming_gather_in0_setup(
        device, "qkv_small_bf16", 1, 2, 2, ttnn.bfloat16, ttnn.ShardDistributionStrategy.CONTIGUOUS_1D
    )
    program_config = setup["program_config"]
    program_config.per_core_N = 1
    program_config.out_block_w = 1
    program_config.out_subblock_w = 1
    _space, pipes = _make_tensor_prefetcher_pipes(device, setup["bank_to_receivers"], 2 * setup["entry_size"])
    with expect_error(RuntimeError, "does not cover the weight's N"):
        _linear_over_pipes(setup, pipes)


@pytest.mark.parametrize(
    "gather_stream_in1,ring_depth",
    [
        (True, "three_blocks"),
        (True, "layer_and_a_half"),
        (False, "layer_and_a_half"),
        (False, "layer_plus_3p5"),
    ],
    ids=[
        "ring_order_three_blocks",
        "ring_order_layer_and_a_half",
        "k_order_layer_and_a_half",
        "k_order_layer_plus_3p5",
    ],
)
def test_tensor_prefetcher_gather_and_mcast_in0_share_pipes(device, gather_stream_in1, ring_depth):
    """An mcast-in0 and a gather-in0 matmul back to back on one pipe set.

    The two consume different K-blocks (``in0_block_w`` tiles for the mcast, a whole in0 shard of K
    for the gather), the gather in ring or K order, so every switch re-grids the rings and the second
    consumer starts from wherever the first left the durable cursor: every gather begins mid-ring,
    behind data that has already gone through. A ring three gather K-blocks deep wraps several times
    in every ring-order gather. A K-order gather needs the ring to hold its whole layer; one a layer
    and a half deep plus half a K-block, or a layer plus three and a half K-blocks, has the layer
    straddle the ring's end at a point that moves from one gather to the next, skipping the trailing
    gap there. The pair runs twice so each config's second invocation has to hit the program cache.
    """
    # Both pair the banks for CONTIGUOUS_1D over the same num_dram_banks x 2 grid, so one pipe set
    # serves both.
    gather = _streaming_gather_in0_setup(
        device,
        "share_gather",
        2,
        2,
        2,
        ttnn.bfloat16,
        ttnn.ShardDistributionStrategy.CONTIGUOUS_1D,
        stream_in1=gather_stream_in1,
    )
    mcast = _mcast_in0_pipe_setup(device, "recv_contig_contiguous", per_core_N=2)
    assert gather["entry_size"] != mcast["entry_size"]

    ring_size = {
        "three_blocks": 3 * max(gather["entry_size"], mcast["entry_size"]),
        "layer_and_a_half": (3 * gather["ring_size"] + 1) * gather["entry_size"] // 2,
        "layer_plus_3p5": (2 * gather["ring_size"] + 7) * gather["entry_size"] // 2,
    }[ring_depth]
    _space, pipes = _make_tensor_prefetcher_pipes(device, gather["bank_to_receivers"], ring_size)

    compute_kernel_config = _hifi4_compute_kernel_config(device)
    consumers = [
        (label, setup, setup["pt_act"].float() @ setup["pt_weight"].float())
        for label, setup in (("mcast", mcast), ("gather", gather))
    ]
    cache_entries_after_first = None
    with tensor_prefetcher_session(device):
        for run in range(2):
            for label, setup, expected in consumers:
                _prefetch_and_check_over_pipes(
                    setup,
                    pipes,
                    expected,
                    compute_kernel_config,
                    f"gather_and_mcast_in0_share_pipes {label} {ring_depth} gather_stream_in1={gather_stream_in1} run={run}",
                )
            if run == 0:
                cache_entries_after_first = device.num_program_cache_entries()

    assert (
        device.num_program_cache_entries() == cache_entries_after_first
    ), "second pass over the two consumers did not hit the program cache"


# ---------------------------------------------------------------------------
# Sparse matmul over PrefetcherPipes (device-selected experts)
# ---------------------------------------------------------------------------
_SPARSE_NUM_EXPERTS = 8
# The fused expert weight is built by make_recv_contig_grouped_weight, which has no K-row-major form.
_SPARSE_WEIGHT_LAYOUTS = {name: strategy for name, strategy in _MCAST_IN0_LAYOUTS.items() if strategy is not None}


def _sparse_pipe_setup(device, weight_layout, per_core_N=1, dtype=ttnn.bfloat16, is_input_a_sparse=False):
    """A fused [1, E, K, N] expert weight sharded [E, K, N / ring] over the mcast-in0 worker ring, its
    activation, and the program config the sparse matmul over pipes runs with.

    The ring and K match ``_mcast_in0_pipe_setup``: two receivers per bank, K = 2 * ring tiles, one
    output block of ``per_core_N`` tiles per worker.
    """
    num_dram_banks = device.dram_grid_size().x
    recv_per_bank = 2
    receiver_count = num_dram_banks * recv_per_bank
    ring_cols = num_dram_banks
    ring_rows = recv_per_bank
    E = _SPARSE_NUM_EXPERTS
    M = ttnn.TILE_SIZE
    k_tiles = 2 * receiver_count
    K = k_tiles * ttnn.TILE_SIZE
    N = receiver_count * per_core_N * ttnn.TILE_SIZE

    torch.manual_seed(zlib.crc32(f"sparse_pipes_{weight_layout}_{per_core_N}_{dtype}_{is_input_a_sparse}".encode()))
    pt_weight = torch.randn(1, E, K, N)
    distribution_strategy = _SPARSE_WEIGHT_LAYOUTS[weight_layout]
    tt_weight = _make_recv_contig_grouped_weight(
        device,
        pt_weight,
        num_dram_banks=num_dram_banks,
        ring_size=receiver_count,
        dtype=dtype,
        distribution_strategy=distribution_strategy,
    )
    bank_to_receivers = _bank_to_receivers(
        distribution_strategy == ttnn.ShardDistributionStrategy.CONTIGUOUS_1D, num_dram_banks, recv_per_bank, ring_cols
    )
    pt_act = torch.randn(1, E if is_input_a_sparse else 1, M, K)
    tt_act = ttnn.from_torch(
        pt_act, device=device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    program_config = ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
        compute_with_storage_grid_size=(ring_cols, ring_rows),
        in0_block_w=1,
        out_subblock_h=1,
        out_subblock_w=per_core_N,
        out_block_h=1,
        out_block_w=per_core_N,
        per_core_M=1,
        per_core_N=per_core_N,
        fuse_batch=False,
        fused_activation=None,
        mcast_in0=True,
        gather_in0=False,
        hop_cores=ttnn.CoreRangeSet([]),
        num_global_cb_receivers=ring_rows,
        untilize_out=False,
        stream_in1=False,
    )
    return {
        "E": E,
        "M": M,
        "N": N,
        "pt_act": pt_act,
        "pt_weight": pt_weight,
        "tt_act": tt_act,
        "tt_weight": tt_weight,
        "bank_to_receivers": bank_to_receivers,
        "program_config": program_config,
        "entry_size": per_core_N * _bytes_per_tile(dtype),
        "is_input_a_sparse": is_input_a_sparse,
        "dtype": dtype,
    }


def _sparse_mask(E, active):
    """A [1, 1, 1, E] mask with ones at the ``active`` experts."""
    mask = torch.zeros(1, 1, 1, E)
    mask[..., list(active)] = 1.0
    return mask


def _to_device_mask(device, mask):
    return ttnn.from_torch(
        mask, device=device, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )


def _sparse_expected(setup, active):
    """Per-expert expected outputs [E, M, N]: A @ W[e] for active e, zeros elsewhere."""
    a = setup["pt_act"].float()
    w = setup["pt_weight"].float()
    out = torch.zeros(setup["E"], setup["M"], setup["N"])
    for e in active:
        out[e] = (a[0, e] if setup["is_input_a_sparse"] else a[0, 0]) @ w[0, e]
    return out


def _check_sparse_output(setup, tt_out, active, label, compact=False):
    """PCC per active expert, exact zeros for the masked-out ones (unless ``compact``, whose output
    holds only the active experts, packed in expert order)."""
    got = ttnn.to_torch(tt_out).float().reshape(-1, setup["M"], setup["N"])
    expected = _sparse_expected(setup, active)
    pcc_threshold = 0.999 if setup["dtype"] == ttnn.bfloat16 else 0.99
    for slot, e in enumerate(sorted(active)):
        passing, output_str = comp_pcc(expected[e], got[slot if compact else e], pcc_threshold)
        logger.info(f"[{label}] expert {e}: {output_str}")
        assert passing, f"{label} expert {e} PCC failed: {output_str}"
    if not compact:
        for e in sorted(set(range(setup["E"])) - set(active)):
            assert torch.count_nonzero(got[e]) == 0, f"{label}: masked-out expert {e} produced non-zero output"


def _sparse_matmul_over_pipes(setup, pipes, sparsity, **kwargs):
    """``ttnn.sparse_matmul`` over the Tensor prefetcher's pipes, which queues its own prefetch request."""
    return ttnn.sparse_matmul(
        setup["tt_act"],
        setup["tt_weight"],
        sparsity=sparsity,
        prefetcher_pipes=pipes,
        program_config=setup["program_config"],
        is_input_a_sparse=setup["is_input_a_sparse"],
        compute_kernel_config=_hifi4_compute_kernel_config(setup["tt_act"].device()),
        dtype=ttnn.bfloat16,
        **kwargs,
    )


@pytest.mark.parametrize("weight_layout", list(_SPARSE_WEIGHT_LAYOUTS), ids=list(_SPARSE_WEIGHT_LAYOUTS))
@pytest.mark.parametrize("per_core_N", [1, 2], ids=["1tile", "2tile"])
@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.bfloat8_b], ids=["bf16", "bfp8"])
@pytest.mark.parametrize("nnz_given", [True, False], ids=["nnz_given", "nnz_none"])
def test_tensor_prefetcher_sparse_matmul_pipes(device, weight_layout, per_core_N, dtype, nnz_given):
    """Sparse matmul whose experts arrive over PrefetcherPipes: the prefetcher reads the mask on device
    and streams only the selected experts' slabs, in the order the matmul skips the others. The second
    run selects a different set of experts (same count, so nnz holds) from a different mask buffer and
    must reuse the cached program."""
    setup = _sparse_pipe_setup(device, weight_layout, per_core_N=per_core_N, dtype=dtype)
    _space, pipes = _make_tensor_prefetcher_pipes(device, setup["bank_to_receivers"], 4 * setup["entry_size"])

    selections = [(0, 2, 3, 6), (1, 4, 5, 7)]
    cache_entries_after_first = None
    with tensor_prefetcher_session(device):
        for run, active in enumerate(selections):
            sparsity = _to_device_mask(device, _sparse_mask(setup["E"], active))
            tt_out = _sparse_matmul_over_pipes(setup, pipes, sparsity, nnz=len(active) if nnz_given else None)
            _check_sparse_output(setup, tt_out, active, f"sparse_pipes {weight_layout} run={run}")
            if run == 0:
                cache_entries_after_first = device.num_program_cache_entries()

    assert (
        device.num_program_cache_entries() == cache_entries_after_first
    ), "second sparse matmul over pipes did not hit the program cache"


def test_tensor_prefetcher_sparse_matmul_pipes_recarved(device):
    """Pipes re-carved in place of dropped ones, at their addresses with their geometry, reuse the sparse
    matmul's cached program: the cache hit rebinds it to the replacements, which deliver the second run's
    experts."""
    setup = _sparse_pipe_setup(device, "recv_contig_strided")
    space, pipes = _make_tensor_prefetcher_pipes(device, setup["bank_to_receivers"], 4 * setup["entry_size"])
    addresses = [(pipe.buffer_address(), pipe.config_address()) for pipe in pipes]

    selections = [(0, 2, 3, 6), (1, 4, 5, 7)]
    cache_entries_after_first = None
    for run, active in enumerate(selections):
        if run > 0:
            del pipes
            gc.collect()
            pipes = ttnn.experimental.create_prefetcher_pipes_for_tensor_prefetcher(
                space, setup["bank_to_receivers"], support_multi_receiver_shards=False
            )
            assert [(pipe.buffer_address(), pipe.config_address()) for pipe in pipes] == addresses
        with tensor_prefetcher_session(device):
            sparsity = _to_device_mask(device, _sparse_mask(setup["E"], active))
            tt_out = _sparse_matmul_over_pipes(setup, pipes, sparsity)
            _check_sparse_output(setup, tt_out, active, f"sparse_pipes_recarved run={run}")
        if run == 0:
            cache_entries_after_first = device.num_program_cache_entries()

    assert (
        device.num_program_cache_entries() == cache_entries_after_first
    ), "sparse matmul over re-carved pipes did not hit the program cache"


@pytest.mark.parametrize("weight_layout", list(_SPARSE_WEIGHT_LAYOUTS), ids=list(_SPARSE_WEIGHT_LAYOUTS))
def test_tensor_prefetcher_sparse_matmul_pipes_input_a_sparse(device, weight_layout):
    """The down projection: A holds one [M, K] slice per expert ([1, E, M, K]), and in0 skips the
    masked-out experts' slices in step with the pipes skipping their weights."""
    setup = _sparse_pipe_setup(device, weight_layout, is_input_a_sparse=True)
    _space, pipes = _make_tensor_prefetcher_pipes(device, setup["bank_to_receivers"], 4 * setup["entry_size"])
    active = (1, 2, 5)
    with tensor_prefetcher_session(device):
        sparsity = _to_device_mask(device, _sparse_mask(setup["E"], active))
        tt_out = _sparse_matmul_over_pipes(setup, pipes, sparsity)
        _check_sparse_output(setup, tt_out, active, f"sparse_pipes_a_sparse {weight_layout}")


def test_tensor_prefetcher_sparse_matmul_pipes_compact_output(device):
    """With nnz and a [1, nnz, M, N] output, the active experts' results are packed in expert order."""
    setup = _sparse_pipe_setup(device, "recv_contig_strided")
    _space, pipes = _make_tensor_prefetcher_pipes(device, setup["bank_to_receivers"], 4 * setup["entry_size"])
    active = (0, 3, 4, 7)
    with tensor_prefetcher_session(device):
        sparsity = _to_device_mask(device, _sparse_mask(setup["E"], active))
        compact_out = ttnn.from_torch(
            torch.zeros(1, len(active), setup["M"], setup["N"]),
            device=device,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        tt_out = _sparse_matmul_over_pipes(setup, pipes, sparsity, nnz=len(active), optional_output_tensor=compact_out)
        _check_sparse_output(setup, tt_out, active, "sparse_pipes_compact", compact=True)


@pytest.mark.parametrize("device_params", [{"trace_region_size": 23887872}], indirect=True)
def test_tensor_prefetcher_sparse_matmul_pipes_trace(device):
    """Captured once, replayed after the mask is rewritten in place: the replayed request reads the
    new mask on device, so the replay streams and computes the newly selected experts."""
    setup = _sparse_pipe_setup(device, "recv_contig_contiguous")
    _space, pipes = _make_tensor_prefetcher_pipes(device, setup["bank_to_receivers"], 4 * setup["entry_size"])
    first, second = (0, 1, 6), (2, 3, 4, 7)
    with tensor_prefetcher_session(device):
        sparsity = _to_device_mask(device, _sparse_mask(setup["E"], first))
        # Warmup compiles and caches the program trace capture needs.
        tt_out = _sparse_matmul_over_pipes(setup, pipes, sparsity)
        _check_sparse_output(setup, tt_out, first, "sparse_pipes_trace warmup")

        trace_id = ttnn.begin_trace_capture(device, cq_id=0)
        tt_out = _sparse_matmul_over_pipes(setup, pipes, sparsity)
        ttnn.end_trace_capture(device, trace_id, cq_id=0)

        for label, active in (("replay first", first), ("replay rewritten", second)):
            host_mask = ttnn.from_torch(_sparse_mask(setup["E"], active), dtype=ttnn.bfloat16)
            ttnn.copy_host_to_device_tensor(host_mask, sparsity)
            # The prefetcher reads the mask off the command queue; fence it behind the write.
            ttnn.experimental.wait_for_cq_on_tensor_prefetcher(device)
            ttnn.execute_trace(device, trace_id, cq_id=0, blocking=True)
            _check_sparse_output(setup, tt_out, active, f"sparse_pipes_trace {label}")

        ttnn.release_trace(device, trace_id)


# Device time ahead of the in-trace mask write: about 3.7 ms at Blackhole's 1.35 GHz AICLK. A prefetcher
# that passed its wait at once would read the mask inside this window, before the write.
_MASK_WRITE_DELAY_CYCLES = 5_000_000


@pytest.mark.parametrize("device_params", [{"trace_region_size": 23887872}], indirect=True)
def test_tensor_prefetcher_sparse_matmul_pipes_trace_mask_written_in_trace(device):
    """The MoE router case: an op inside the trace writes the mask the prefetcher reads. Every replay
    raises an op signal after that write, and the captured wait ahead of the sparse matmul holds its
    request for that replay's signal, so the prefetcher never reads the previous replay's mask -- even
    with the write held back behind a device delay. The selections keep the expert count, so a stale
    mask shows up as wrong experts rather than a hang."""
    setup = _sparse_pipe_setup(device, "recv_contig_contiguous")
    _space, pipes = _make_tensor_prefetcher_pipes(device, setup["bank_to_receivers"], 4 * setup["entry_size"])
    selections = [(0, 1, 6), (2, 3, 4), (1, 5, 7), (0, 1, 6)]
    signal_id = 1

    def routed_sparse_matmul(mask_source, sparsity):
        rows, cols = device.shape[0], device.shape[1]
        ttnn.apply_device_delay(device, [[_MASK_WRITE_DELAY_CYCLES] * cols for _ in range(rows)])
        ttnn.copy(mask_source, sparsity)
        ttnn.experimental.signal_tensor_prefetcher(device, signal_id)
        ttnn.experimental.queue_tensor_prefetcher_wait_for_signal(device, signal_id, capture_into_trace=True)
        return _sparse_matmul_over_pipes(setup, pipes, sparsity)

    with tensor_prefetcher_session(device):
        mask_source = _to_device_mask(device, _sparse_mask(setup["E"], selections[0]))
        sparsity = _to_device_mask(device, _sparse_mask(setup["E"], ()))
        tt_out = routed_sparse_matmul(mask_source, sparsity)
        _check_sparse_output(setup, tt_out, selections[0], "sparse_pipes_trace_in_trace warmup")

        trace_id = ttnn.begin_trace_capture(device, cq_id=0)
        tt_out = routed_sparse_matmul(mask_source, sparsity)
        ttnn.end_trace_capture(device, trace_id, cq_id=0)

        for replay, active in enumerate(selections):
            host_mask = ttnn.from_torch(_sparse_mask(setup["E"], active), dtype=ttnn.bfloat16)
            ttnn.copy_host_to_device_tensor(host_mask, mask_source)
            ttnn.execute_trace(device, trace_id, cq_id=0, blocking=True)
            _check_sparse_output(setup, tt_out, active, f"sparse_pipes_trace_in_trace replay={replay}")

        ttnn.release_trace(device, trace_id)


def test_tensor_prefetcher_sparse_matmul_pipes_rejects_ungrouped_selector(device, expect_error):
    """A selector picks groups of a grouped weight; a rank-2 shard has none."""
    setup = _mcast_in0_pipe_setup(device, "recv_contig_strided")
    _space, pipes = _make_tensor_prefetcher_pipes(device, setup["bank_to_receivers"], 2 * setup["entry_size"])
    sparsity = _to_device_mask(device, _sparse_mask(_SPARSE_NUM_EXPERTS, (0,)))
    with tensor_prefetcher_session(device):
        with expect_error(RuntimeError, "is not a grouped weight"):
            ttnn.experimental.queue_tensor_prefetcher_request(
                device, [(setup["tt_weight"], setup["block_count"], [], sparsity)], prefetcher_pipes=pipes
            )


def test_tensor_prefetcher_sparse_matmul_pipes_rejects_mask_of_wrong_length(device, expect_error):
    """The mask needs one entry per expert."""
    setup = _sparse_pipe_setup(device, "recv_contig_strided")
    _space, pipes = _make_tensor_prefetcher_pipes(device, setup["bank_to_receivers"], 4 * setup["entry_size"])
    short_mask = _to_device_mask(device, _sparse_mask(setup["E"] - 1, (0,)))
    block_count = ttnn.experimental.tensor_prefetcher_block_count_for_matmul_1d(
        setup["program_config"], setup["tt_weight"], prefetcher_pipes=pipes
    )
    with tensor_prefetcher_session(device):
        with expect_error(RuntimeError, "single row of one entry per group"):
            ttnn.experimental.queue_tensor_prefetcher_request(
                device, [(setup["tt_weight"], block_count, [], short_mask)], prefetcher_pipes=pipes
            )


def test_tensor_prefetcher_sparse_matmul_pipes_rejects_outer_batch(device, expect_error):
    """Two outer batches need two mask pages; the prefetcher reads one."""
    setup = _sparse_pipe_setup(device, "recv_contig_strided")
    _space, pipes = _make_tensor_prefetcher_pipes(device, setup["bank_to_receivers"], 4 * setup["entry_size"])
    act = ttnn.from_torch(
        torch.randn(1, 2, setup["M"], setup["pt_act"].shape[-1]),
        device=device,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
    )
    sparsity = _to_device_mask(device, torch.ones(1, 2, 1, setup["E"]))
    with expect_error(RuntimeError, "reads one sparsity page"):
        ttnn.sparse_matmul(
            act,
            setup["tt_weight"],
            sparsity=sparsity,
            program_config=setup["program_config"],
            prefetcher_pipes=pipes,
        )


def _to_device_indices(device, ids, layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG):
    """A [1, 1, 1, k] UINT16 list of expert ids."""
    return ttnn.from_torch(
        torch.tensor([[[list(ids)]]], dtype=torch.int32),
        device=device,
        dtype=ttnn.uint16,
        layout=layout,
        memory_config=memory_config,
    )


def _check_indexed_output(setup, tt_out, ids, label):
    """Indexed output slot i holds expert ids[i]: A @ W[ids[i]], or A[i] @ W[ids[i]] when A is sparse (one
    slice per output slot)."""
    got = ttnn.to_torch(tt_out).float().reshape(-1, setup["M"], setup["N"])
    assert got.shape[0] == len(ids), f"{label}: expected {len(ids)} output slots, got {got.shape[0]}"
    a = setup["pt_act"].float()
    w = setup["pt_weight"].float()
    pcc_threshold = 0.999 if setup["dtype"] == ttnn.bfloat16 else 0.99
    for slot, e in enumerate(ids):
        expected = (a[0, slot] if setup["is_input_a_sparse"] else a[0, 0]) @ w[0, e]
        passing, output_str = comp_pcc(expected, got[slot], pcc_threshold)
        logger.info(f"[{label}] slot {slot} expert {e}: {output_str}")
        assert passing, f"{label} slot {slot} (expert {e}) PCC failed: {output_str}"


_INDEX_PLACEMENTS = {
    "rm_dram": (ttnn.ROW_MAJOR_LAYOUT, ttnn.DRAM_MEMORY_CONFIG),
    "tile_dram": (ttnn.TILE_LAYOUT, ttnn.DRAM_MEMORY_CONFIG),
    "rm_l1": (ttnn.ROW_MAJOR_LAYOUT, ttnn.L1_MEMORY_CONFIG),
    "tile_l1": (ttnn.TILE_LAYOUT, ttnn.L1_MEMORY_CONFIG),
}


@pytest.mark.parametrize("placement", list(_INDEX_PLACEMENTS), ids=list(_INDEX_PLACEMENTS))
@pytest.mark.parametrize("ids", [(5, 0, 3), (2, 2), (7,)], ids=["unsorted", "repeated", "single"])
def test_tensor_prefetcher_sparse_matmul_pipes_indices(device, placement, ids):
    """Indexed (gather) mode over the pipes: the op queues an index-list selector over `indices`, so the
    prefetcher streams exactly the listed experts in list order (unsorted and repeated ids included), and
    compact output slot i holds expert ids[i]. TILE ids (what ttnn.topk returns) and L1-interleaved ids are
    read as they are. A second call with other ids reuses the cached program."""
    setup = _sparse_pipe_setup(device, "recv_contig_strided")
    _space, pipes = _make_tensor_prefetcher_pipes(device, setup["bank_to_receivers"], 4 * setup["entry_size"])
    layout, memory_config = _INDEX_PLACEMENTS[placement]
    # Never read in indexed mode, but still required, with one entry per expert.
    sparsity = _to_device_mask(device, _sparse_mask(setup["E"], ()))
    other_ids = tuple((e + 1) % setup["E"] for e in ids)
    cache_entries_after_first = None
    with tensor_prefetcher_session(device):
        for run, run_ids in enumerate((ids, other_ids)):
            indices = _to_device_indices(device, run_ids, layout=layout, memory_config=memory_config)
            tt_out = _sparse_matmul_over_pipes(setup, pipes, sparsity, indices=indices)
            _check_indexed_output(setup, tt_out, run_ids, f"sparse_pipes_indices {placement} run={run}")
            if run == 0:
                cache_entries_after_first = device.num_program_cache_entries()
    assert (
        device.num_program_cache_entries() == cache_entries_after_first
    ), "second indexed sparse matmul over pipes did not hit the program cache"


def test_tensor_prefetcher_sparse_matmul_pipes_indices_input_a_sparse(device):
    """The down projection in indexed mode: A holds one [M, K] slice per output slot ([1, k, M, K], the
    compact output of the gate/up projections), and slot i multiplies A[i] by expert ids[i]."""
    setup = _sparse_pipe_setup(device, "recv_contig_contiguous", is_input_a_sparse=True)
    _space, pipes = _make_tensor_prefetcher_pipes(device, setup["bank_to_receivers"], 4 * setup["entry_size"])
    ids = (6, 1, 4)
    pt_act = torch.randn(1, len(ids), setup["M"], setup["pt_act"].shape[-1])
    tt_act = ttnn.from_torch(
        pt_act, device=device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    setup = {**setup, "pt_act": pt_act, "tt_act": tt_act}
    sparsity = _to_device_mask(device, _sparse_mask(setup["E"], ()))
    with tensor_prefetcher_session(device):
        tt_out = _sparse_matmul_over_pipes(setup, pipes, sparsity, indices=_to_device_indices(device, ids))
        _check_indexed_output(setup, tt_out, ids, "sparse_pipes_indices_a_sparse")


def test_tensor_prefetcher_sparse_matmul_pipes_rejects_bias(device, expect_error):
    """A per-group bias is read by expert id, which the pipes do not deliver. The call is rejected before it
    queues its prefetch request, so the next call over the same pipes gets only its own experts."""
    setup = _sparse_pipe_setup(device, "recv_contig_strided")
    _space, pipes = _make_tensor_prefetcher_pipes(device, setup["bank_to_receivers"], 4 * setup["entry_size"])
    sparsity = _to_device_mask(device, _sparse_mask(setup["E"], ()))
    bias = ttnn.from_torch(
        torch.zeros(setup["E"], ttnn.TILE_SIZE, setup["N"]),
        device=device,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
    )
    with tensor_prefetcher_session(device):
        with expect_error(RuntimeError, "does not support a per-group bias"):
            _sparse_matmul_over_pipes(setup, pipes, sparsity, indices=_to_device_indices(device, (0, 1)), bias=bias)
        ids = (2, 5)
        tt_out = _sparse_matmul_over_pipes(setup, pipes, sparsity, indices=_to_device_indices(device, ids))
        _check_indexed_output(setup, tt_out, ids, "sparse_pipes_indices after a rejected call")


def test_tensor_prefetcher_sparse_matmul_pipes_rejects_indices_on_several_cores(device, expect_error):
    """The prefetcher reads `indices` from one NoC endpoint, so an L1 shard grid of two cores is rejected by the op
    before it queues its prefetch request, and the next call over the same pipes gets only its own experts."""
    setup = _sparse_pipe_setup(device, "recv_contig_strided")
    _space, pipes = _make_tensor_prefetcher_pipes(device, setup["bank_to_receivers"], 4 * setup["entry_size"])
    sparsity = _to_device_mask(device, _sparse_mask(setup["E"], ()))
    two_cores = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 0))})
    ids = (2, 5)
    sharded_indices = _to_device_indices(
        device,
        ids,
        memory_config=ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(two_cores, [1, len(ids)], ttnn.ShardOrientation.ROW_MAJOR),
        ),
    )
    with tensor_prefetcher_session(device):
        with expect_error(RuntimeError, "the Tensor prefetcher reads `indices` on device"):
            _sparse_matmul_over_pipes(setup, pipes, sparsity, indices=sharded_indices)
        tt_out = _sparse_matmul_over_pipes(setup, pipes, sparsity, indices=_to_device_indices(device, ids))
        _check_indexed_output(setup, tt_out, ids, "sparse_pipes_indices after a rejected call")


def test_tensor_prefetcher_rejects_index_list_tile_transposed_within_faces(device, expect_error):
    """A tile transposed within its faces puts the ids a face height apart, not at a stick's offsets, so the
    prefetcher would stream the wrong groups; the request is rejected."""
    setup = _sparse_pipe_setup(device, "recv_contig_strided")
    _space, pipes = _make_tensor_prefetcher_pipes(device, setup["bank_to_receivers"], 4 * setup["entry_size"])
    block_count = ttnn.experimental.tensor_prefetcher_block_count_for_matmul_1d(
        setup["program_config"], setup["tt_weight"], prefetcher_pipes=pipes
    )
    transposed_ids = ttnn.from_torch(
        torch.tensor([[[[3, 1, 2]]]], dtype=torch.int32),
        device=device,
        dtype=ttnn.uint16,
        layout=ttnn.TILE_LAYOUT,
        tile=ttnn.Tile((32, 32), transpose_tile=True),
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    index_list = ttnn.experimental.TensorPrefetcherSelectorMode.INDEX_LIST
    with tensor_prefetcher_session(device):
        with expect_error(RuntimeError, "must not transpose within its faces"):
            ttnn.experimental.queue_tensor_prefetcher_request(
                device,
                [(setup["tt_weight"], block_count, [], transposed_ids, index_list)],
                prefetcher_pipes=pipes,
            )


def _router_logits(E, ids, rank):
    """Router logits of the given rank whose top-k experts are `ids`, in that (descending score) order."""
    logits = torch.linspace(-4.0, -1.0, E)
    for rank_in_topk, e in enumerate(ids):
        logits[e] = 4.0 - rank_in_topk
    return logits.reshape([1] * (rank - 1) + [E])


def _device_router_logits(device, E, ids, rank):
    return ttnn.from_torch(
        _router_logits(E, ids, rank),
        device=device,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


def _topk_routed_sparse_matmul(setup, pipes, sparsity, logits, signal_id, capture_into_trace=False):
    """MoE decode routing: topk -- held back by a device delay -- writes the top-3 expert ids and raises the op
    signal from its own kernel, and the wait queued ahead of the sparse matmul's prefetch request holds the
    prefetcher until it has. Returns topk's ids and the matmul's output."""
    device = logits.device()
    ttnn.apply_device_delay(device, [[_MASK_WRITE_DELAY_CYCLES] * device.shape[1]] * device.shape[0])
    _values, tt_ids = ttnn.topk(logits, k=3, dim=-1, prefetcher_signal_id=signal_id)
    ttnn.experimental.queue_tensor_prefetcher_wait_for_signal(device, signal_id, capture_into_trace=capture_into_trace)
    return tt_ids, _sparse_matmul_over_pipes(setup, pipes, sparsity, indices=tt_ids)


@pytest.mark.parametrize("rank", [2, 4], ids=["2d_logits", "4d_logits"])
def test_tensor_prefetcher_sparse_matmul_pipes_topk_signal(device, rank):
    """The MoE decode routing path with nothing in between: ttnn.topk writes the expert ids and raises the op
    signal from its own kernel, the prefetcher waits for it and reads topk's TILE ids as an index list, and the
    sparse matmul fills slot i with expert ids[i] -- topk's descending-score order."""
    setup = _sparse_pipe_setup(device, "recv_contig_strided")
    _space, pipes = _make_tensor_prefetcher_pipes(device, setup["bank_to_receivers"], 4 * setup["entry_size"])
    sparsity = _to_device_mask(device, _sparse_mask(setup["E"], ()))
    signal_id = 2
    with tensor_prefetcher_session(device):
        for run, ids in enumerate(((6, 1, 3), (0, 7, 2))):
            logits = _device_router_logits(device, setup["E"], ids, rank)
            tt_ids, tt_out = _topk_routed_sparse_matmul(setup, pipes, sparsity, logits, signal_id)
            assert ttnn.to_torch(tt_ids).flatten().tolist() == list(ids)
            _check_indexed_output(setup, tt_out, ids, f"sparse_pipes_topk_signal rank={rank} run={run}")


@pytest.mark.parametrize("device_params", [{"trace_region_size": 23887872}], indirect=True)
def test_tensor_prefetcher_sparse_matmul_pipes_topk_signal_trace(device):
    """topk -> captured wait -> sparse matmul over pipes, captured into a trace: every replay's topk signals
    once its ids land, so the replayed request reads that replay's ids even with topk held back behind a
    device delay."""
    setup = _sparse_pipe_setup(device, "recv_contig_contiguous")
    _space, pipes = _make_tensor_prefetcher_pipes(device, setup["bank_to_receivers"], 4 * setup["entry_size"])
    sparsity = _to_device_mask(device, _sparse_mask(setup["E"], ()))
    selections = [(0, 1, 6), (5, 2, 3), (7, 4, 1), (0, 1, 6)]
    signal_id = 3
    with tensor_prefetcher_session(device):
        logits = _device_router_logits(device, setup["E"], selections[0], 4)
        _tt_ids, tt_out = _topk_routed_sparse_matmul(setup, pipes, sparsity, logits, signal_id, capture_into_trace=True)
        _check_indexed_output(setup, tt_out, selections[0], "sparse_pipes_topk_trace warmup")

        trace_id = ttnn.begin_trace_capture(device, cq_id=0)
        _tt_ids, tt_out = _topk_routed_sparse_matmul(setup, pipes, sparsity, logits, signal_id, capture_into_trace=True)
        ttnn.end_trace_capture(device, trace_id, cq_id=0)

        for replay, ids in enumerate(selections):
            host_logits = ttnn.from_torch(
                _router_logits(setup["E"], ids, 4), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT
            )
            ttnn.copy_host_to_device_tensor(host_logits, logits)
            ttnn.execute_trace(device, trace_id, cq_id=0, blocking=True)
            _check_indexed_output(setup, tt_out, ids, f"sparse_pipes_topk_trace replay={replay}")

        ttnn.release_trace(device, trace_id)


def test_tensor_prefetcher_sparse_matmul_pipes_rejects_ring_without_lookahead(device, expect_error):
    """The in1 reader keeps one K-block of lookahead, so a one-block ring would deadlock."""
    setup = _sparse_pipe_setup(device, "recv_contig_strided")
    _space, pipes = _make_tensor_prefetcher_pipes(device, setup["bank_to_receivers"], setup["entry_size"])
    sparsity = _to_device_mask(device, _sparse_mask(setup["E"], (0,)))
    with expect_error(RuntimeError, "at least 2 in1 K-blocks"):
        ttnn.sparse_matmul(
            setup["tt_act"],
            setup["tt_weight"],
            sparsity=sparsity,
            program_config=setup["program_config"],
            prefetcher_pipes=pipes,
        )


@pytest.mark.parametrize(
    "shape, k, message",
    [
        # Two tile rows on the single-core factory are written by two cores.
        ((1, 1, 64, 64), 4, "are written by 2 cores"),
        # Wide k on Blackhole takes the large-k composite route, where several ops write the indices.
        ((1, 1, 32, 8192), 128, "large-k route"),
    ],
    ids=["two_writer_cores", "large_k_route"],
)
def test_topk_prefetcher_signal_rejects_multiple_writers(device, expect_error, shape, k, message):
    """One signal releases one wait, so topk raises it only when one core writes the indices."""
    tt_input = ttnn.from_torch(torch.randn(shape), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    with tensor_prefetcher_session(device):
        with expect_error(RuntimeError, message):
            ttnn.topk(tt_input, k=k, dim=-1, prefetcher_signal_id=0)
