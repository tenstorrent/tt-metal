# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""ttnn.dram_prefetcher delivering into worker-sender PrefetcherPipes instead of a GlobalCircularBuffer.

Layout used throughout: reader (pipe sender) b reads DRAM bank b, and its R receivers are the row-major
workers b*R .. b*R + R - 1 of the matmul grid, the order an mcast_in0 matmul over the pipes expects its
K-blocks in. The matmul grid is as wide as fits a whole number of banks' receivers, so each bank's
receivers are one row segment; the senders follow row-major in the rows below it, bank b's being the b-th
(the (num_banks - 1 - b)-th with reversed senders). The gather_in0 test places the senders inside its ring
instead (_GatherLayout).

See tt_metal/impl/buffers/prefetcher_matmul_design.md for the delivery contract.
"""

import contextlib
import gc

import pytest
import torch
import ttnn
from loguru import logger

from tests.tt_eager.python_api_testing.sweep_tests.comparison_funcs import comp_pcc
from tt_py_test_utils_common.utility_functions import skip_for_slow_dispatch
from tests.ttnn.unit_tests.operations.prefetcher_common import (
    bank_receivers_contiguous,
    bytes_per_tile,
    make_krow_major_weight,
    round_up,
)
from tests.ttnn.unit_tests.operations.prefetcher_support import require_tensor_prefetcher

# Two weights whose per-receiver blocks differ in size, so every tensor switch re-sizes the pipes:
# (dtype, per-receiver output width in tiles).
_TWO_TENSORS = [(ttnn.bfloat16, 2), (ttnn.bfloat8_b, 1)]


def _core_range(x0, y0, x1, y1):
    return ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(x0, y0), ttnn.CoreCoord(x1, y1))})


def _one_core_per_range(cores):
    """The CoreCoords ``cores`` as a CoreRangeSet of one core per range, in order."""
    return ttnn.CoreRangeSet([ttnn.CoreRange(core, core) for core in cores])


class _Layout:
    """Reader, receiver and matmul geometry for `recv_per_reader` receivers per DRAM bank."""

    # One K-block per pipe entry, in0_block_w tiles deep.
    in0_block_w = 2

    def __init__(self, device, recv_per_reader, reverse_senders=False):
        grid = device.compute_with_storage_grid_size()
        self.num_banks = device.dram_grid_size().x
        self.recv_per_reader = recv_per_reader
        self.num_blocks = self.num_banks * recv_per_reader
        banks_per_row = max(
            k for k in range(1, self.num_banks + 1) if self.num_banks % k == 0 and k * recv_per_reader <= grid.x
        )
        self.matmul_grid = (banks_per_row * recv_per_reader, self.num_banks // banks_per_row)
        self.receiver_cores = _core_range(0, 0, self.matmul_grid[0] - 1, self.matmul_grid[1] - 1)
        self.worker_cores = self.receiver_cores
        # The senders, then one core that is neither a sender nor a receiver.
        cores = [ttnn.CoreCoord(i % grid.x, self.matmul_grid[1] + i // grid.x) for i in range(self.num_banks + 1)]
        assert cores[-1].y < grid.y, f"{self.num_banks} senders do not fit below the {self.matmul_grid} matmul grid"
        self.sender_cores = _one_core_per_range(cores[:-1])
        self.spare_core = cores[-1]
        self._bank_senders = cores[-2::-1] if reverse_senders else cores[:-1]

    @property
    def k_tiles(self):
        return self.num_blocks * self.in0_block_w

    def bank_receivers(self, b):
        """Bank b's receivers: the row-major matmul workers b*R .. b*R + R - 1, a row segment."""
        return bank_receivers_contiguous(b, self.recv_per_reader, ring_cols=self.matmul_grid[0])

    def sender_receiver_mapping(self):
        """Bank b's (sender, receivers), in bank order."""
        return [(self._bank_senders[b], self.bank_receivers(b)) for b in range(self.num_banks)]

    def entry_size(self, dtype, per_core_n):
        """Bytes each receiver is delivered per block: one in1 K-block of the matmul."""
        return self.in0_block_w * per_core_n * bytes_per_tile(dtype)


class _GatherLayout(_Layout):
    """A gather_in0 ring with the senders inside its bounding box, as a model places its prefetcher's
    readers among the matmul's workers.

    The senders fill the grid's middle column from the top, and the column right of it once that one is
    full. The ring is every other row of the other columns, row-major, as far as it reaches; bank b's
    receivers are ring positions b*R .. b*R + R - 1. The workers' sub-device is every core but the
    senders, so it is not a rectangle, and the ring's bounding box crosses the senders' sub-device.
    """

    def __init__(self, device, recv_per_reader):
        grid = device.compute_with_storage_grid_size()
        self.num_banks = device.dram_grid_size().x
        self.recv_per_reader = recv_per_reader
        self.num_blocks = self.num_banks * recv_per_reader
        sender_x = grid.x // 2
        self._bank_senders = [ttnn.CoreCoord(sender_x + b // grid.y, b % grid.y) for b in range(self.num_banks)]
        sender_xs = {core.x for core in self._bank_senders}
        ring_cells = [ttnn.CoreCoord(x, y) for y in range(0, grid.y, 2) for x in range(grid.x) if x not in sender_xs]
        self.ring = ring_cells[: self.num_blocks]
        assert len(self.ring) == self.num_blocks, f"a {self.num_blocks}-core ring does not fit every other row"
        self.receiver_cores = _one_core_per_range(self.ring)
        self.sender_cores = _one_core_per_range(self._bank_senders)
        self.worker_cores = _core_range(0, 0, grid.x - 1, grid.y - 1).subtract(self.sender_cores)

    def bank_receivers(self, b):
        """Bank b's receivers: ring positions b*R .. b*R + R - 1."""
        return _one_core_per_range(self.ring[b * self.recv_per_reader : (b + 1) * self.recv_per_reader])


def _make_pipes(device, layout, ring_size, mapping=None, receiver_domain=None):
    """A worker PrefetcherPipeSpace over the layout's senders and receivers and the pipes carved from it.

    Returns (space, pipes); the space must outlive the pipes, so callers keep both.
    """
    mapping = layout.sender_receiver_mapping() if mapping is None else mapping
    space = ttnn.experimental.create_prefetcher_pipe_space(
        device,
        sender_cores=layout.sender_cores,
        receiver_domain=layout.receiver_cores if receiver_domain is None else receiver_domain,
        ring_size=ring_size,
        max_receivers_per_pipe=max(receivers.num_cores() for _, receivers in mapping),
    )
    return space, space.create_pipes(mapping)


def _ring_size(device, entry_sizes):
    """Two and a half of the largest entry: the matmul needs two resident K-blocks, and the half block
    makes the ring a non-multiple of every entry size, so each wrap skips a gap."""
    return round_up(5 * max(entry_sizes) // 2, ttnn.get_l1_alignment(device))


def _make_weights(device, layout, tensor_kinds, num_layers, seed=0):
    """Per layer and tensor, a [K, N] weight width-sharded over the DRAM banks, plus the address tensor.

    Returns (pt_weights, tt_weights, tt_addrs), the weight lists indexed [layer * num_tensors + t].
    """
    torch.manual_seed(seed)
    K = layout.k_tiles * ttnn.TILE_SIZE
    pt_weights, tt_weights = [], []
    for _ in range(num_layers):
        for dtype, per_core_n in tensor_kinds:
            N = layout.num_blocks * per_core_n * ttnn.TILE_SIZE
            pt_weight = torch.randn(1, 1, K, N)
            pt_weights.append(pt_weight)
            tt_weights.append(make_krow_major_weight(device, pt_weight, layout.num_banks, dtype))
    return pt_weights, tt_weights, _make_addrs(device, tt_weights, layout.sender_cores)


def _make_addrs(device, tt_weights, grid):
    """The address tensor: every weight's address, [layer][tensor], as one row in each of `grid`'s shards."""
    addr_row = torch.tensor([w.buffer_address() for w in tt_weights], dtype=torch.int64).reshape(1, -1)
    return ttnn.as_tensor(
        addr_row.repeat(grid.num_cores(), 1),
        device=device,
        dtype=ttnn.uint32,
        memory_config=ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(grid, [1, len(tt_weights)], ttnn.ShardOrientation.ROW_MAJOR),
        ),
        layout=ttnn.ROW_MAJOR_LAYOUT,
    )


@contextlib.contextmanager
def _prefetcher_sub_devices(device, layout):
    """The prefetcher on its own sub-device, so its persistent program does not block the consumers.

    Yields the worker sub-device id; stalls only on it while the body runs, as
    prefetcher_common.run_prefetcher_mm does.
    """
    sub_device_manager = device.create_sub_device_manager(
        [ttnn.SubDevice([layout.sender_cores]), ttnn.SubDevice([layout.worker_cores])], 0
    )
    device.load_sub_device_manager(sub_device_manager)
    worker_sub_device_id = ttnn.SubDeviceId(1)
    try:
        yield worker_sub_device_id
    finally:
        device.reset_sub_device_stall_group()
        device.clear_loaded_sub_device_manager()
        device.remove_sub_device_manager(sub_device_manager)


_READ_CMD_BUF_VC_PROBE = """
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t out_addr = get_arg_val<uint32_t>(0);
    const uint32_t ctrl = NOC_CMD_BUF_READ_REG(noc_index, read_cmd_buf, NOC_CTRL);
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(out_addr) = (ctrl >> 13) & 0x3;
}
"""


def _assert_reader_vcs_restored(device, layout):
    shard_spec = ttnn.ShardSpec(layout.sender_cores, (ttnn.TILE_SIZE, ttnn.TILE_SIZE), ttnn.ShardOrientation.ROW_MAJOR)
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([layout.num_banks * ttnn.TILE_SIZE, ttnn.TILE_SIZE]),
        ttnn.uint32,
        ttnn.TILE_LAYOUT,
        device,
        ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, shard_spec),
    )
    runtime_args = ttnn.RuntimeArgs()
    for core, _ in layout.sender_receiver_mapping():
        runtime_args[core.x][core.y] = [out.buffer_address()]
    probe = ttnn.KernelDescriptor(
        kernel_source=_READ_CMD_BUF_VC_PROBE,
        source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
        core_ranges=layout.sender_cores,
        runtime_args=runtime_args,
        config=ttnn.ReaderConfigDescriptor(),
    )
    ttnn.generic_op([out, out], ttnn.ProgramDescriptor(kernels=[probe], cbs=[], semaphores=[]))
    vcs = ttnn.to_torch(out).to(torch.int64)[:: ttnn.TILE_SIZE, 0].tolist()
    assert vcs == [1] * layout.num_banks, f"Expected firmware read VC 1 on every sender, got {vcs}"


@skip_for_slow_dispatch("sub-device managers need fast dispatch")
@pytest.mark.parametrize("num_layers", [1, 2], ids=["1layer", "2layers"])
@pytest.mark.parametrize("num_tensors", [1, 2], ids=["1tensor", "2tensors"])
def test_worker_pipes_completion(device, num_tensors, num_layers):
    """Every block reaches every receiver: a discard consumer drains exactly what the prefetcher pushes.

    With two tensors the entry size changes at every tensor switch, on both ends: the prefetcher re-sizes
    its pipes mid-program, and each consumer program attaches at its tensor's size.
    """
    layout = _Layout(device, recv_per_reader=2)
    tensor_kinds = _TWO_TENSORS[:num_tensors]
    entry_sizes = [layout.entry_size(dtype, per_core_n) for dtype, per_core_n in tensor_kinds]
    _space, pipes = _make_pipes(device, layout, _ring_size(device, entry_sizes))
    _pt, tt_weights, tt_addrs = _make_weights(device, layout, tensor_kinds, num_layers)

    with _prefetcher_sub_devices(device, layout) as worker_sub_device_id:
        ttnn.dram_prefetcher(tt_weights[:num_tensors] + [tt_addrs], num_layers, prefetcher_pipes=pipes)
        device.set_sub_device_stall_group([worker_sub_device_id])
        for _layer in range(num_layers):
            for entry_size in entry_sizes:
                ttnn.experimental.test_tensor_prefetcher_pipe_consumer(
                    device, num_iters=layout.num_blocks, page_size_bytes=entry_size, prefetcher_pipes=pipes
                )
        device.reset_sub_device_stall_group()
        ttnn.synchronize_device(device)

    if device.arch() != ttnn.device.Arch.QUASAR:
        _assert_reader_vcs_restored(device, layout)


def _matmul_program_config(layout, per_core_n):
    return ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
        compute_with_storage_grid_size=layout.matmul_grid,
        in0_block_w=layout.in0_block_w,
        out_subblock_h=1,
        out_subblock_w=per_core_n,
        out_block_h=1,
        out_block_w=per_core_n,
        per_core_M=1,
        per_core_N=per_core_n,
        fuse_batch=True,
        fused_activation=None,
        mcast_in0=True,
        gather_in0=False,
    )


@skip_for_slow_dispatch("sub-device managers need fast dispatch")
@pytest.mark.parametrize("enable_performance_mode", [False, True], ids=["counted", "perf"])
@pytest.mark.parametrize("num_layers", [1, 2], ids=["1layer", "2layers"])
@pytest.mark.parametrize("recv_per_reader", [1, 2], ids=["1recv", "2recv"])
def test_worker_pipes_matmul(device, recv_per_reader, num_layers, enable_performance_mode):
    """dram_prefetcher over pipes feeding mcast_in0 matmuls: each receiver's K-blocks are its output columns'.

    Performance mode skips the reader's NoC counter updates, so the reader's exit re-sync and the writer's
    release of it get exercised with counters that are actually stale.
    """
    _check_matmuls(device, _Layout(device, recv_per_reader), num_layers, enable_performance_mode)


@skip_for_slow_dispatch("sub-device managers need fast dispatch")
def test_worker_pipes_matmul_recarved_pipes(device):
    """Pipes re-carved in place of dropped ones, at their addresses with their geometry, reuse every program
    cached for them: the cache hits rebind dram_prefetcher and the matmuls to the replacements."""
    _check_matmuls(
        device, _Layout(device, recv_per_reader=1), num_layers=1, enable_performance_mode=False, recarve=True
    )


@skip_for_slow_dispatch("sub-device managers need fast dispatch")
def test_worker_pipes_readers_follow_pipe_order(device):
    """Reader i drives the i-th pipe given, wherever its sender sits.

    The senders are reversed, so the pipes' order is the reverse of their senders' row-major order; only
    the pipes' order sends each bank to the receivers whose output columns it holds.
    """
    layout = _Layout(device, recv_per_reader=1, reverse_senders=True)
    _check_matmuls(device, layout, num_layers=1, enable_performance_mode=False)


@skip_for_slow_dispatch("sub-device managers need fast dispatch")
def test_worker_pipes_command_list_moves_pipes(device, expect_error):
    """A recorded dram_prefetcher and matmul replay concurrently, and update_args moves both to other pipes.

    The ring holds 2.5 blocks, so the prefetcher finishes only while the matmul drains it.
    """
    layout = _Layout(device, recv_per_reader=1)
    dtype, per_core_n = _TWO_TENSORS[0]
    ring_size = _ring_size(device, [layout.entry_size(dtype, per_core_n)])
    _space, pipes = _make_pipes(device, layout, ring_size)
    _moved_space, moved = _make_pipes(device, layout, ring_size)
    assert moved[0].buffer_address() != pipes[0].buffer_address()
    pt_weights, tt_weights, tt_addrs = _make_weights(device, layout, [(dtype, per_core_n)], num_layers=1)
    pt_act = torch.randn(1, 1, ttnn.TILE_SIZE, layout.k_tiles * ttnn.TILE_SIZE)
    tt_act = ttnn.from_torch(
        pt_act, device=device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    expected = pt_act.float() @ pt_weights[0].float()
    program_config = _matmul_program_config(layout, per_core_n)
    compute_kernel_config = _compute_kernel_config(device)
    with _prefetcher_sub_devices(device, layout) as worker_sub_device_id:
        device.set_sub_device_stall_group([worker_sub_device_id])
        builder = ttnn.CommandListBuilder(device)
        with builder:
            ttnn.dram_prefetcher(tt_weights + [tt_addrs], 1, prefetcher_pipes=ttnn.CmdListParam(pipes, "pipes"))
            tt_out = ttnn.matmul(
                tt_act,
                tt_weights[0],
                program_config=program_config,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                compute_kernel_config=compute_kernel_config,
                sub_device_id=worker_sub_device_id,
                prefetcher_pipes=ttnn.CmdListParam(pipes, "pipes"),
            )
        command_list = builder.build()
        builder.clear()
        with builder:
            ttnn.dram_prefetcher(tt_weights + [tt_addrs], 1, prefetcher_pipes=ttnn.CmdListParam(pipes, "pipes"))
        pf_list = builder.build()
        builder.clear()
        with builder:
            tt_mm_out = ttnn.matmul(
                tt_act,
                tt_weights[0],
                program_config=program_config,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                compute_kernel_config=compute_kernel_config,
                sub_device_id=worker_sub_device_id,
                prefetcher_pipes=ttnn.CmdListParam(pipes, "pipes"),
            )
        mm_list = builder.build()
        builder.deallocate()
        with expect_error(RuntimeError, "was recorded with"):
            command_list.update_args({"pipes": moved[:-1]})
        with expect_error(RuntimeError, "is a PrefetcherPipe list"):
            command_list.update_args({"pipes": 1.0})
        for target in (pipes, moved):
            command_list.update_args({"pipes": target})
            for replay in range(2):
                command_list.enqueue()
                passing, message = comp_pcc(expected, ttnn.to_torch(tt_out), 0.999)
                assert passing, f"{'moved' if target is moved else 'recorded'} pipes, replay {replay}: {message}"
        # Pair each patched op against an unrecorded peer on `moved` to prove update_args moved both off `pipes`.
        device.reset_sub_device_stall_group()
        ttnn.synchronize_device(device)
        device.set_sub_device_stall_group([worker_sub_device_id])
        pf_list.update_args({"pipes": moved})
        pf_list.enqueue(blocking=False)
        tt_pf_out = ttnn.matmul(
            tt_act,
            tt_weights[0],
            program_config=program_config,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            compute_kernel_config=compute_kernel_config,
            sub_device_id=worker_sub_device_id,
            prefetcher_pipes=moved,
        )
        device.reset_sub_device_stall_group()
        ttnn.synchronize_device(device)
        passing, message = comp_pcc(expected, ttnn.to_torch(tt_pf_out), 0.999)
        assert passing, f"patched dram_prefetcher with unrecorded matmul on moved pipes: {message}"

        device.set_sub_device_stall_group([worker_sub_device_id])
        mm_list.update_args({"pipes": moved})
        ttnn.dram_prefetcher(tt_weights + [tt_addrs], 1, prefetcher_pipes=moved)
        mm_list.enqueue()
        device.reset_sub_device_stall_group()
        ttnn.synchronize_device(device)
        passing, message = comp_pcc(expected, ttnn.to_torch(tt_mm_out), 0.999)
        assert passing, f"unrecorded dram_prefetcher with patched matmul on moved pipes: {message}"

        pf_list.deallocate()
        mm_list.deallocate()
        command_list.deallocate()


def _check_matmuls(device, layout, num_layers, enable_performance_mode, recarve=False):
    """Runs dram_prefetcher over the layout's pipes into mcast_in0 matmuls and checks every output.

    Two weights of different block sizes per layer; run twice, and the second run must reuse every
    cached program. The second run's weights and address tensor are new allocations of the same specs,
    allocated while the first run's are still alive and holding different values, so a cache hit that kept
    the first run's address tensor bound would read the first run's weights and fail the check. With
    `recarve`, the first run's pipes are dropped and re-carved from their space before the second run, so
    its cache hits must rebind the programs to the replacements as well.
    """
    entry_sizes = [layout.entry_size(dtype, per_core_n) for dtype, per_core_n in _TWO_TENSORS]
    space, pipes = _make_pipes(device, layout, _ring_size(device, entry_sizes))
    runs = [_make_weights(device, layout, _TWO_TENSORS, num_layers, seed=run) for run in range(2)]

    M = ttnn.TILE_SIZE
    K = layout.k_tiles * ttnn.TILE_SIZE
    pt_act = torch.randn(1, 1, M, K)
    tt_act = ttnn.from_torch(
        pt_act, device=device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    program_configs = [_matmul_program_config(layout, per_core_n) for _, per_core_n in _TWO_TENSORS]
    compute_kernel_config = _compute_kernel_config(device)

    num_tensors = len(_TWO_TENSORS)
    cache_entries = []
    with _prefetcher_sub_devices(device, layout) as worker_sub_device_id:
        for run, (pt_weights, tt_weights, tt_addrs) in enumerate(runs):
            if recarve and run > 0:
                addresses = [(pipe.buffer_address(), pipe.config_address()) for pipe in pipes]
                del pipes
                gc.collect()
                pipes = space.create_pipes(layout.sender_receiver_mapping())
                assert [(pipe.buffer_address(), pipe.config_address()) for pipe in pipes] == addresses
            ttnn.dram_prefetcher(
                tt_weights[:num_tensors] + [tt_addrs],
                num_layers,
                enable_performance_mode=enable_performance_mode,
                prefetcher_pipes=pipes,
            )
            device.set_sub_device_stall_group([worker_sub_device_id])
            outputs = []
            for layer in range(num_layers):
                for t in range(num_tensors):
                    outputs.append(
                        ttnn.matmul(
                            tt_act,
                            tt_weights[layer * num_tensors + t],
                            program_config=program_configs[t],
                            memory_config=ttnn.DRAM_MEMORY_CONFIG,
                            compute_kernel_config=compute_kernel_config,
                            sub_device_id=worker_sub_device_id,
                            prefetcher_pipes=pipes,
                        )
                    )
            ttnn.synchronize_device(device)
            device.reset_sub_device_stall_group()
            cache_entries.append(device.num_program_cache_entries())

            for idx, tt_out in enumerate(outputs):
                expected = pt_act.float() @ pt_weights[idx].float()
                passing, output_str = comp_pcc(expected, ttnn.to_torch(tt_out), 0.999)
                logger.info(
                    f"[worker_pipes recv={layout.recv_per_reader} run={run} layer={idx // num_tensors} t={idx % num_tensors}] {output_str}"
                )
                assert passing, f"run {run} layer {idx // num_tensors} tensor {idx % num_tensors}: {output_str}"

    assert cache_entries[0] > 0, "the program cache is disabled, so the cache-hit check below would prove nothing"
    assert cache_entries[1] == cache_entries[0], f"second run built new programs: cache entries {cache_entries}"


def _compute_kernel_config(device):
    return ttnn.init_device_compute_kernel_config(
        device.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=True,
    )


@skip_for_slow_dispatch("sub-device managers need fast dispatch")
def test_worker_pipes_gather_in0_matmul_senders_inside_ring(device):
    """dram_prefetcher over pipes feeding gather_in0 matmuls whose ring surrounds the senders.

    The matmul's kernels also run on the idle cores around its ring, but never on the senders, which
    belong to the prefetcher's sub-device and run the prefetcher meanwhile. The senders deliver each
    worker its K-blocks in K order, so the matmul reads them with stream_in1=False from a ring that holds
    the whole layer and a block and a half more, which starts the second layer mid-ring.
    """
    layout = _GatherLayout(device, recv_per_reader=2)
    num_layers = 2
    dtype, per_core_n = _TWO_TENSORS[0]
    ring_size = round_up(
        (2 * layout.num_blocks + 3) * layout.entry_size(dtype, per_core_n) // 2, ttnn.get_l1_alignment(device)
    )
    _space, pipes = _make_pipes(device, layout, ring_size)
    pt_weights, tt_weights, tt_addrs = _make_weights(device, layout, [(dtype, per_core_n)], num_layers)

    M = ttnn.TILE_SIZE
    K = layout.k_tiles * ttnn.TILE_SIZE
    N = layout.num_blocks * per_core_n * ttnn.TILE_SIZE

    def ring_sharded(width):
        return ttnn.create_sharded_memory_config(
            shape=(M, width),
            core_grid=layout.receiver_cores,
            strategy=ttnn.ShardStrategy.WIDTH,
            orientation=ttnn.ShardOrientation.ROW_MAJOR,
            use_height_and_width_as_shard_shape=True,
        )

    pt_act = torch.randn(1, 1, M, K)
    tt_act = ttnn.from_torch(
        pt_act,
        device=device,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ring_sharded(K // layout.num_blocks),
    )
    grid = device.compute_with_storage_grid_size()
    program_config = ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
        compute_with_storage_grid_size=(grid.x, grid.y),
        in0_block_w=layout.in0_block_w,
        out_subblock_h=1,
        out_subblock_w=per_core_n,
        per_core_M=1,
        per_core_N=per_core_n,
        fuse_batch=True,
        fused_activation=None,
        mcast_in0=False,
        gather_in0=True,
        hop_cores=ttnn.CoreRangeSet([]),
        num_global_cb_receivers=1,
        untilize_out=False,
        stream_in1=False,
    )

    out_memory_config = ring_sharded(N // layout.num_blocks)
    compute_kernel_config = _compute_kernel_config(device)

    with _prefetcher_sub_devices(device, layout) as worker_sub_device_id:
        ttnn.dram_prefetcher(tt_weights[:1] + [tt_addrs], num_layers, prefetcher_pipes=pipes)
        device.set_sub_device_stall_group([worker_sub_device_id])
        outputs = [
            ttnn.matmul(
                tt_act,
                tt_weights[layer],
                program_config=program_config,
                memory_config=out_memory_config,
                compute_kernel_config=compute_kernel_config,
                sub_device_id=worker_sub_device_id,
                prefetcher_pipes=pipes,
            )
            for layer in range(num_layers)
        ]
        ttnn.synchronize_device(device)
        device.reset_sub_device_stall_group()

        for layer, tt_out in enumerate(outputs):
            passing, output_str = comp_pcc(pt_act.float() @ pt_weights[layer].float(), ttnn.to_torch(tt_out), 0.999)
            logger.info(f"[worker_pipes gather_in0 layer={layer}] {output_str}")
            assert passing, f"layer {layer}: {output_str}"


def _rejection_setup(device):
    """One tensor, one layer, one receiver per reader. Returns (layout, tensors, ring_size, entry_size)."""
    layout = _Layout(device, recv_per_reader=1)
    tensor_kinds = _TWO_TENSORS[:1]
    _pt, tt_weights, tt_addrs = _make_weights(device, layout, tensor_kinds, num_layers=1)
    entry_size = layout.entry_size(*tensor_kinds[0])
    return layout, tt_weights + [tt_addrs], 4 * entry_size, entry_size


def test_worker_pipes_rejects_both_targets(device, expect_error):
    layout, tensors, ring_size, _entry = _rejection_setup(device)
    _space, pipes = _make_pipes(device, layout, ring_size)
    gcb = ttnn.create_global_circular_buffer(device, layout.sender_receiver_mapping(), ring_size)
    with expect_error(RuntimeError, "needs exactly one delivery target"):
        ttnn.dram_prefetcher(tensors, 1, gcb, prefetcher_pipes=pipes)


def test_worker_pipes_rejects_no_target(device, expect_error):
    _layout, tensors, _ring, _entry = _rejection_setup(device)
    with expect_error(RuntimeError, "needs exactly one delivery target"):
        ttnn.dram_prefetcher(tensors, 1)


def test_worker_pipes_rejects_dram_sender_pipes(device, expect_error):
    require_tensor_prefetcher(device)
    layout, tensors, ring_size, _entry = _rejection_setup(device)
    space = ttnn.experimental.create_prefetcher_pipe_space(
        device,
        sender_cores=ttnn.CoreRangeSet(set()),
        receiver_domain=layout.receiver_cores,
        ring_size=ring_size,
        max_receivers_per_pipe=1,
        num_dram_senders=layout.num_banks,
    )
    bank_to_receivers = [(b, layout.bank_receivers(b)) for b in range(layout.num_banks)]
    pipes = ttnn.experimental.create_prefetcher_pipes_for_tensor_prefetcher(space, bank_to_receivers)
    with expect_error(RuntimeError, "DRAM-sender pipes belong to the Tensor prefetcher"):
        ttnn.dram_prefetcher(tensors, 1, prefetcher_pipes=pipes)


def test_worker_pipes_rejects_differing_receiver_counts(device, expect_error):
    layout, tensors, ring_size, _entry = _rejection_setup(device)
    # Reader 0 also feeds a core outside the layout; every other reader has one receiver.
    spare = layout.spare_core
    extra_receiver = _core_range(spare.x, spare.y, spare.x, spare.y)
    mapping = layout.sender_receiver_mapping()
    mapping[0] = (mapping[0][0], mapping[0][1].merge(extra_receiver))
    _space, pipes = _make_pipes(
        device, layout, ring_size, mapping, receiver_domain=layout.receiver_cores.merge(extra_receiver)
    )
    with expect_error(RuntimeError, "same number of receivers per reader"):
        ttnn.dram_prefetcher(tensors, 1, prefetcher_pipes=pipes)


def test_worker_pipes_rejects_too_few_pipes(device, expect_error):
    layout, tensors, ring_size, _entry = _rejection_setup(device)
    _space, pipes = _make_pipes(device, layout, ring_size)
    with expect_error(RuntimeError, "needs one PrefetcherPipe per reader core"):
        ttnn.dram_prefetcher(tensors, 1, prefetcher_pipes=pipes[:-1])


def test_worker_pipes_rejects_block_larger_than_ring(device, expect_error):
    layout, tensors, _ring, entry_size = _rejection_setup(device)
    _space, pipes = _make_pipes(device, layout, entry_size - ttnn.get_l1_alignment(device))
    with expect_error(RuntimeError, "but the pipes' ring is only"):
        ttnn.dram_prefetcher(tensors, 1, prefetcher_pipes=pipes)


def test_worker_pipes_rejects_shared_sender(device, expect_error):
    layout, tensors, ring_size, _entry = _rejection_setup(device)
    _space, pipes = _make_pipes(device, layout, ring_size)
    # Readers 0 and 1 would both run on pipe 0's sender.
    with expect_error(RuntimeError, "shares sender"):
        ttnn.dram_prefetcher(tensors, 1, prefetcher_pipes=pipes[:1] + pipes[:-1])


def test_worker_pipes_rejects_addrs_off_the_readers(device, expect_error):
    layout, tensors, ring_size, _entry = _rejection_setup(device)
    _space, pipes = _make_pipes(device, layout, ring_size)
    tt_addrs = _make_addrs(device, tensors[:-1], layout.receiver_cores)
    with expect_error(RuntimeError, "tensor_addrs must be sharded over the reader cores"):
        ttnn.dram_prefetcher(tensors[:-1] + [tt_addrs], 1, prefetcher_pipes=pipes)


def test_worker_pipes_rejects_addrs_missing_a_layer(device, expect_error):
    layout, tensors, ring_size, _entry = _rejection_setup(device)
    _space, pipes = _make_pipes(device, layout, ring_size)
    # The address tensor holds one layer's addresses, but the prefetcher is asked for two layers.
    with expect_error(RuntimeError, "must hold the address of every tensor of every layer"):
        ttnn.dram_prefetcher(tensors, 2, prefetcher_pipes=pipes)


def test_worker_pipes_rejects_partial_tile_split(device, expect_error):
    layout = _Layout(device, recv_per_reader=2)
    K = layout.k_tiles * ttnn.TILE_SIZE
    # Three tiles per bank cannot be split evenly over two receivers.
    shard_width = 3 * ttnn.TILE_SIZE
    weight = make_krow_major_weight(
        device, torch.randn(1, 1, K, layout.num_banks * shard_width), layout.num_banks, ttnn.bfloat16
    )
    _space, pipes = _make_pipes(device, layout, _ring_size(device, [layout.entry_size(ttnn.bfloat16, 2)]))
    with expect_error(RuntimeError, "does not split evenly over the 2 receiver cores per sender"):
        ttnn.dram_prefetcher([weight, _make_addrs(device, [weight], layout.sender_cores)], 1, prefetcher_pipes=pipes)
