# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""On-device sampler for LLaDA: low-confidence remasking (arXiv 2502.09992) at temperature 0.

Every step predicts a token for each generated position, scores it by its softmax probability, and writes the most
confident prediction among the positions that are still masked. The vocabulary is split over the mesh axis ``mesh_axis``.

The work is done by three small programs in ``kernels/sampler``, run with ``ttnn.generic_op``; ``stats.hpp`` there
describes the numbers they exchange. Token ids are held in FP32, which is exact below 2^24.
"""

import struct
from pathlib import Path

import torch

import ttnn
from models.tt_dit.utils.generic_op import accessor_args, cb_descriptor, compute_config, kernel_descriptor

MASK_TOKEN_ID = 126336

KERNEL_DIR = Path(__file__).parent / "kernels" / "sampler"
TILE = 32
TILE_BYTES = 4096  # FP32
NUM_STATS = 4
TILE_ROWS_PER_STATS_TILE = 4  # merged_page() in stats.hpp
MAX_PARTS = 16  # blocks per tile: cores that can share a tile row, and chips that can share the vocabulary
READ_BATCH = 8  # tiles; a multiple of CHUNK in stats_sfpu.hpp
CB_LOGITS, CB_PART, CB_SLOTS, CB_MERGED, CB_SCRATCH = range(5)  # as in stats.hpp


def _core_set(cores):
    return ttnn.CoreRangeSet([ttnn.CoreRange(core, core) for core in cores])


def _fp32_tiles(cb, tiles, cores):
    return cb_descriptor(cb, tiles, cores, TILE_BYTES, ttnn.float32)


def _allocate(shape, device):
    return ttnn.allocate_tensor_on_device(
        ttnn.Shape(shape), ttnn.float32, ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG
    )


def _addresses(*tensors):
    return [tensor.buffer_address() for tensor in tensors]


def _per_core(cores, args):
    runtime_args = ttnn.RuntimeArgs()
    for core, values in zip(cores, args, strict=True):
        runtime_args[core.x][core.y] = values
    return runtime_args


def _kernel(name, cores, config, *, compile_time=(), common=(), per_core=None):
    return kernel_descriptor(str(KERNEL_DIR / name), cores, compile_time, common, config, per_core)


def _scan(logits):
    """Per row of this chip's logits: peak, its local id, and the softmax mass in units of the peak.

    A tile row is split over a group of cores, whose first one merges their results.
    """
    device = logits.device()
    tile_rows, tile_columns = logits.shape[-2] // TILE, logits.shape[-1] // TILE
    grid = device.compute_with_storage_grid_size()
    parts = min(grid.x * grid.y // tile_rows, tile_columns, MAX_PARTS)
    if parts == 0 or logits.shape[-2] % TILE or logits.shape[-1] % TILE:
        raise ValueError(f"cannot split logits {logits.shape} over a {grid.x}x{grid.y} grid")

    cores = [ttnn.CoreCoord(i % grid.x, i // grid.x) for i in range(tile_rows * parts)]
    starts = [tile_columns * part // parts for part in range(parts + 1)]
    reader_args, writer_args, compute_args = [], [], []
    for i in range(len(cores)):
        tile_row, part = divmod(i, parts)
        first, tiles = starts[part], starts[part + 1] - starts[part]
        leader = device.worker_core_from_logical_core(cores[tile_row * parts])
        reader_args.append([tile_row * tile_columns + first, tiles])
        writer_args.append([part, leader.x, leader.y, int(part == 0), tile_row])
        compute_args.append([first, tiles, int(part == 0)])

    stats = _allocate([1, 1, TILE, -(-tile_rows // TILE_ROWS_PER_STATS_TILE) * TILE], device)
    core_set = _core_set(cores)
    program = ttnn.ProgramDescriptor(
        kernels=[
            _kernel(
                "scan_reader.cpp",
                core_set,
                ttnn.ReaderConfigDescriptor(),
                compile_time=[READ_BATCH, *accessor_args(logits)],
                common=_addresses(logits),
                per_core=_per_core(cores, reader_args),
            ),
            _kernel(
                "scan_writer.cpp",
                core_set,
                ttnn.WriterConfigDescriptor(),
                compile_time=[parts, *accessor_args(stats)],
                common=_addresses(stats),
                per_core=_per_core(cores, writer_args),
            ),
            _kernel(
                "scan_compute.cpp",
                core_set,
                compute_config(full_sync=True, unpack_to_dest_fp32=(CB_LOGITS, CB_SLOTS)),
                compile_time=[parts],
                per_core=_per_core(cores, compute_args),
            ),
        ],
        semaphores=[ttnn.SemaphoreDescriptor(id=0, core_ranges=core_set, initial_value=0)],
        cbs=[
            _fp32_tiles(CB_LOGITS, 2 * READ_BATCH, core_set),
            _fp32_tiles(CB_PART, NUM_STATS, core_set),
            _fp32_tiles(CB_SLOTS, NUM_STATS, core_set),
            _fp32_tiles(CB_MERGED, 1, core_set),
            _fp32_tiles(CB_SCRATCH, 1, core_set),
        ],
    )
    return ttnn.generic_op([logits, stats], program)


def _combine(stats, *, rows, num_shards, shard_width):
    """(token, probability) from the statistics of all chips, [1, num_shards, 32, ...]. One core per tile row."""
    device = stats.device()
    tile_rows = rows // TILE
    grid = device.compute_with_storage_grid_size()
    cores = [ttnn.CoreCoord(i % grid.x, i // grid.x) for i in range(tile_rows)]
    core_set = _core_set(cores)
    tile_row_args = [[tile_row] for tile_row in range(tile_rows)]
    token, probability = (_allocate([1, 1, 1, rows], device) for _ in range(2))
    program = ttnn.ProgramDescriptor(
        kernels=[
            _kernel(
                "combine_reader.cpp",
                core_set,
                ttnn.ReaderConfigDescriptor(),
                compile_time=[num_shards, stats.shape[-1] // TILE, *accessor_args(stats)],
                common=_addresses(stats),
                per_core=_per_core(cores, tile_row_args),
            ),
            _kernel(
                "combine_writer.cpp",
                core_set,
                ttnn.WriterConfigDescriptor(),
                compile_time=accessor_args(token, probability),
                common=_addresses(token, probability),
                per_core=_per_core(cores, tile_row_args),
            ),
            _kernel(
                "combine_compute.cpp",
                core_set,
                compute_config(full_sync=True, unpack_to_dest_fp32=(CB_SLOTS,)),
                compile_time=[num_shards, shard_width],
            ),
        ],
        semaphores=[],
        cbs=[
            _fp32_tiles(CB_SLOTS, NUM_STATS, core_set),
            _fp32_tiles(CB_MERGED, 1, core_set),
            _fp32_tiles(CB_SCRATCH, 2, core_set),
        ],
    )
    ttnn.generic_op([stats, token, probability], program)
    return token, probability


def _unmask(token, probability, opens_at, tokens, step_index):
    """Write the most confident open prediction into ``tokens`` and add 1 to ``step_index``, both in place."""
    positions = tokens.shape[-1]
    mask_bits = struct.unpack("<I", struct.pack("<f", float(MASK_TOKEN_ID)))[0]
    tensors = [token, probability, opens_at, tokens, step_index]
    lines = 4 * -(-positions // TILE) + 1  # line 0 of every tile of the five tensors
    core = _core_set([ttnn.CoreCoord(0, 0)])
    program = ttnn.ProgramDescriptor(
        kernels=[
            _kernel(
                "unmask.cpp",
                core,
                ttnn.ReaderConfigDescriptor(),
                compile_time=[positions, mask_bits, *accessor_args(*tensors)],
                common=_addresses(*tensors),
            )
        ],
        semaphores=[],
        cbs=[cb_descriptor(CB_SCRATCH, 1, core, lines * TILE * 4, ttnn.uint32)],
    )
    ttnn.generic_op(tensors, program)


def predict_tokens(logits, *, ccl_manager, mesh_axis=1):
    """Most likely token of every row and its softmax probability, over a vocabulary split across ``mesh_axis``.

    Args:
        logits: [1, 1, rows, vocab / devices] tiles per device, BFLOAT16 or FLOAT32. Both sizes are multiples of 32.

    Returns:
        (token, probability), each [1, 1, 1, rows] FLOAT32 tiles, equal on every device. Ties go to the lowest id.
    """
    rows, shard_width = logits.shape[-2], logits.shape[-1]
    num_shards = logits.device().shape[mesh_axis]
    if num_shards > MAX_PARTS:
        raise ValueError(f"the vocabulary is split over {num_shards} devices; the kernels take {MAX_PARTS}")
    if logits.dtype != ttnn.float32:
        logits = ttnn.typecast(logits, ttnn.float32)
    stats = ccl_manager.all_gather_persistent_buffer(_scan(logits), dim=1, mesh_axis=mesh_axis)
    return _combine(stats, rows=rows, num_shards=num_shards, shard_width=shard_width)


class LLaDASampler:
    """State and step of the sampler. All state lives on device, so ``step`` can run inside a trace.

    ``block_length`` is data, not part of the program: ``reset`` takes a new one without a retrace. One token is
    written per step (as many steps as generated tokens), which is LLaDA's schedule at ``steps == gen_length``.
    """

    def __init__(self, mesh_device, *, ccl_manager, gen_length=256, mesh_axis=1):
        self.mesh_device = mesh_device
        self.ccl_manager = ccl_manager
        self.gen_length = gen_length
        self.mesh_axis = mesh_axis

        self.tokens = self._to_device(torch.full((gen_length,), MASK_TOKEN_ID))
        self.opens_at = self._to_device(torch.zeros(gen_length))
        self.step_index = self._to_device(torch.zeros(1))

    def _host_tensor(self, values):
        return ttnn.from_torch(
            values.reshape(1, 1, 1, -1).to(torch.float32),
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh_device),
        )

    def _to_device(self, values):
        return ttnn.to_device(self._host_tensor(values), self.mesh_device, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    def reset(self, *, block_length):
        """Start a request: every position masked, step 0. Writes from host; call outside a trace."""
        if block_length <= 0 or self.gen_length % block_length:
            raise ValueError(f"block_length {block_length} does not divide gen_length {self.gen_length}")
        # A block of n positions takes n steps, so the block starting at position p opens at step p. Earlier
        # blocks stay open: a position whose prediction was the mask token itself is still masked and competes.
        opens_at = torch.arange(self.gen_length) // block_length * block_length
        ttnn.copy_host_to_device_tensor(self._host_tensor(opens_at), self.opens_at)
        ttnn.copy_host_to_device_tensor(
            self._host_tensor(torch.full((self.gen_length,), MASK_TOKEN_ID)), self.tokens
        )
        ttnn.copy_host_to_device_tensor(self._host_tensor(torch.zeros(1)), self.step_index)

    def step(self, logits):
        """Write one token, given the logits [1, 1, gen_length, vocab / devices] of the generated positions."""
        token, probability = predict_tokens(logits, ccl_manager=self.ccl_manager, mesh_axis=self.mesh_axis)
        _unmask(token, probability, self.opens_at, self.tokens, self.step_index)

    def token_ids(self):
        """Generated ids so far, [1, 1, 1, gen_length] row-major UINT32, as ``ttnn.embedding`` takes them."""
        return ttnn.to_layout(ttnn.typecast(self.tokens, ttnn.uint32), ttnn.ROW_MAJOR_LAYOUT)
