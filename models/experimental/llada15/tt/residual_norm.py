# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Residual add and distributed RMSNorm in one program (``kernels/residual_norm``), on a ring of four chips.

It replaces a typecast of the update to FLOAT32, the add, and ``dit_fused_distributed_rmsnorm``. That op gives each
tile row one core. Here four cores share a tile row, and all arithmetic is FLOAT32.

Between the blocks of a model the residual can stay on the cores that work on it (``stay=True``). Reading and writing it
over the NoC takes longer than the arithmetic.
"""

import struct
from pathlib import Path

import ttnn
from models.tt_dit.utils.generic_op import accessor_args, cb_descriptor, compute_config, kernel_descriptor

KERNEL_DIR = Path(__file__).parent / "kernels" / "residual_norm"
TILE = 32
TILE_BYTES = {ttnn.float32: 4096, ttnn.bfloat16: 2048, ttnn.bfloat8_b: 1088}
HEADER_BYTES = 256  # at least a fabric packet header

# As in layout.hpp
TILES, ROW_CORES, GROUP_ROWS, CHIPS, CHIP_TILES = 8, 4, 12, 4, 2
CHIP_BYTES = CHIP_TILES * 4096
(
    CB_RESIDUAL,
    CB_SUM,
    CB_SUM_OUT,
    CB_UPDATE,
    CB_SQUARES,
    CB_STICK,
    CB_GATHERED,
    CB_INVERSE,
    CB_WEIGHT,
    CB_WEIGHT_PAGE,
    CB_OUT,
    CB_HEADERS,
    CB_UPDATE_2,
) = range(13)
ARRIVED, GATHERED = range(2)  # semaphores

# One group of 48 cores per link: x, y, width, height, then its forwarder. On 11x10 cores. The forwarder multicasts on
# NoC 1, which runs to the left and up, so it sits at the lower right corner of its rectangle or just below.
GROUPS = [((0, 0, 6, 8), (5, 8)), ((6, 0, 5, 10), (10, 9))]


def _cores(rectangles) -> ttnn.CoreRangeSet:
    return ttnn.CoreRangeSet(
        [ttnn.CoreRange(ttnn.CoreCoord(x, y), ttnn.CoreCoord(x + w - 1, y + h - 1)) for x, y, w, h in rectangles]
    )


class ResidualNorm:
    """The program and what its forwarders keep between calls. One instance serves all blocks of a model."""

    def __init__(self, mesh_device: ttnn.MeshDevice, *, epsilon: float) -> None:
        self._device = mesh_device
        self._epsilon = epsilon
        self._forwarders = [ttnn.CoreCoord(*forwarder) for _, forwarder in GROUPS]
        forwarders = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in self._forwarders])
        words = CHIPS * CHIP_BYTES // 4
        memory = ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(forwarders, [1, words], ttnn.ShardOrientation.ROW_MAJOR),
        )
        shape = ttnn.Shape([1, 1, len(GROUPS), words])
        # Peers may be one call ahead, so calls alternate.
        self._buffers = [
            ttnn.allocate_tensor_on_device(shape, ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, mesh_device, memory)
            for _ in range(2)
        ]
        self._received = [ttnn.create_global_semaphore(mesh_device, forwarders, 0) for _ in range(2)]
        self._calls = 0
        self._workers = [
            [(x0 + i % w, y0 + i // w) for i in range(w * h)][: GROUP_ROWS * ROW_CORES] for (x0, y0, w, h), _ in GROUPS
        ]
        self._worker_set = _cores([(x, y, 1, 1) for group in self._workers for x, y in group])

    def _is_resident(self, x: ttnn.Tensor) -> bool:
        return x.memory_config().is_sharded()

    def _allocate_resident(self) -> ttnn.Tensor:
        """A place for the residual on its cores. Its shape is that of the memory, a row of tiles per core."""
        shard = [TILE, TILES * TILE]
        memory = ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(self._worker_set, shard, ttnn.ShardOrientation.ROW_MAJOR),
        )
        shape = ttnn.Shape([1, 1, len(GROUPS) * GROUP_ROWS * ROW_CORES * TILE, TILES * TILE])
        return ttnn.allocate_tensor_on_device(shape, ttnn.float32, ttnn.TILE_LAYOUT, self._device, memory)

    @staticmethod
    def supports(mesh_device: ttnn.MeshDevice, topology: ttnn.Topology, num_links: int, shape) -> bool:
        grid = mesh_device.compute_with_storage_grid_size()
        return (
            topology == ttnn.Topology.Ring
            and num_links == len(GROUPS)
            and tuple(mesh_device.shape) == (1, CHIPS)
            and (grid.x, grid.y) == (11, 10)
            and tuple(shape) == (1, 1, len(GROUPS) * GROUP_ROWS * TILE, ROW_CORES * TILES * TILE)
        )

    def __call__(
        self,
        x: ttnn.Tensor,
        update: ttnn.Tensor,
        *,
        weight: ttnn.Tensor,
        dtype: ttnn.DataType,
        stay: bool = False,
        memory_config: ttnn.MemoryConfig = ttnn.L1_MEMORY_CONFIG,
    ) -> tuple[ttnn.Tensor, ttnn.Tensor]:
        """x + update, FLOAT32, and its RMSNorm over the width of all chips times ``weight``, in ``dtype``.

        ``x`` is FLOAT32, ``update`` BFLOAT16 or BFLOAT8_B, ``weight`` BFLOAT16 [1, width]; all are interleaved tiles.
        With ``stay`` the sum stays on the cores of this program, and only another call can take it, as its ``x``. Such
        an ``x`` is overwritten.
        """
        interleaved = lambda kind: ttnn.allocate_tensor_on_device(
            update.shape, kind, ttnn.TILE_LAYOUT, self._device, memory_config
        )
        if stay:
            total = x if self._is_resident(x) else self._allocate_resident()
        else:
            total = interleaved(ttnn.float32)
        out = interleaved(dtype)
        turn = self._calls % 2
        self._calls += 1
        program = ttnn.MeshProgramDescriptor()
        for chip in range(CHIPS):
            at = ttnn.MeshCoordinate(0, chip)
            program[ttnn.MeshCoordinateRange(at, at)] = self._chip_program(chip, turn, x, update, weight, total, out)
        ttnn.generic_op([x, update, weight, self._buffers[turn], total, out], program)
        return total, out

    def _chip_program(self, chip, turn, x, update, weight, total, out) -> ttnn.ProgramDescriptor:
        device, buffer = self._device, self._buffers[turn]
        nodes = [device.get_fabric_node_id(ttnn.MeshCoordinate(0, i)) for i in range(CHIPS)]
        noc = lambda x, y: device.worker_core_from_logical_core(ttnn.CoreCoord(x, y))

        worker_set = self._worker_set
        forwarder_set = _cores([(x, y, 1, 1) for _, (x, y) in GROUPS])
        # Every core that a multicast reaches must have the buffers it writes to.
        everywhere = _cores([r for r, _ in GROUPS] + [(5, 8, 1, 1)])

        # The connections add their own semaphores to these.
        connections = ttnn.ProgramDescriptor(
            kernels=[],
            semaphores=[ttnn.SemaphoreDescriptor(id=i, core_ranges=everywhere, initial_value=0) for i in range(2)],
            cbs=[],
        )
        reader, writer, compute, forwarder = (ttnn.RuntimeArgs() for _ in range(4))
        for link, ((x0, y0, w, h), (fx, fy)) in enumerate(GROUPS):
            to = noc(fx, fy)
            for i, (cx, cy) in enumerate(self._workers[link]):
                row, core = divmod(i, ROW_CORES)
                first = (link * GROUP_ROWS + row) * ROW_CORES * TILES + core * TILES
                reader[cx][cy] = [first, core * TILES]
                writer[cx][cy] = [first, to.x, to.y, row, core]
                compute[cx][cy] = [row]
            start, end = noc(x0 + w - 1, y0 + h - 1), noc(x0, y0)  # NoC 1 runs from the high to the low coordinates
            inside = x0 <= fx < x0 + w and y0 <= fy < y0 + h
            # As the stock op: the farthest chip is reached forwards from odd chips and backwards from even ones.
            hops = (1, 2) if chip % 2 == 0 else (2, 1)
            args = [buffer.buffer_address(), ttnn.get_global_semaphore_address(self._received[turn]), chip, *hops]
            args += [start.x, start.y, end.x, end.y, w * h - inside]
            for neighbour in ((chip + 1) % CHIPS, (chip - 1) % CHIPS):
                args += [
                    1,
                    *ttnn.setup_fabric_connection(
                        device, nodes[chip], nodes[neighbour], link, connections, self._forwarders[link]
                    ),
                ]
            forwarder[fx][fy] = args

        config = compute_config(
            full_sync=True, unpack_to_dest_fp32=(CB_RESIDUAL, CB_SUM, CB_SQUARES, CB_GATHERED, CB_INVERSE)
        )
        config.bfp8_pack_precise = True  # else the packer cuts bits off before it rounds to BFLOAT8_B
        bits = lambda value: struct.unpack("<I", struct.pack("<f", value))[0]

        def kernel(name, core_set, config, compile_time, tensors, per_core, common=()):
            addresses = [t.buffer_address() for t in tensors]
            compile_time = [*compile_time, *accessor_args(*tensors)]
            return kernel_descriptor(
                str(KERNEL_DIR / name), core_set, compile_time, [*addresses, *common], config, per_core
            )

        def cb(index, pages, dtype):
            return cb_descriptor(index, pages, everywhere, TILE_BYTES[dtype], dtype)

        fp32 = ttnn.float32
        resident = next((t for t in (x, total) if self._is_resident(t)), None)
        if resident is None:
            residual = cb(CB_RESIDUAL, TILES, fp32)
        else:
            residual = ttnn.cb_descriptor_from_sharded_tensor(CB_RESIDUAL, resident)
        views = [f for index in (CB_RESIDUAL, CB_SUM, CB_SUM_OUT) for f in cb(index, TILES, fp32).format_descriptors]
        residual.format_descriptors = views
        return ttnn.ProgramDescriptor(
            kernels=[
                kernel(
                    "reader.cpp",
                    worker_set,
                    ttnn.ReaderConfigDescriptor(),
                    [GATHERED, int(not self._is_resident(x))],
                    [x, update, weight],
                    reader,
                ),
                kernel(
                    "writer.cpp",
                    worker_set,
                    ttnn.WriterConfigDescriptor(),
                    [ARRIVED, int(not self._is_resident(total))],
                    [update, total, out],
                    writer,
                    [buffer.buffer_address() + chip * CHIP_BYTES],
                ),
                kernel(
                    "compute.cpp",
                    worker_set,
                    config,
                    [bits(1 / (CHIPS * out.shape[-1])), bits(self._epsilon), int(out.dtype == ttnn.bfloat16)],
                    [],
                    compute,
                ),
                kernel(
                    "forwarder.cpp",
                    forwarder_set,
                    ttnn.WriterConfigDescriptor(),
                    [ARRIVED, GATHERED, GROUP_ROWS * ROW_CORES],
                    [],
                    forwarder,
                ),
            ],
            semaphores=connections.semaphores,
            cbs=[
                residual,
                cb(CB_UPDATE, TILES // 2, update.dtype),
                cb(CB_UPDATE_2, TILES // 2, update.dtype),
                cb(CB_SQUARES, 1, fp32),
                cb(CB_STICK, 1, fp32),
                cb(CB_GATHERED, CHIPS * CHIP_TILES, fp32),
                cb(CB_INVERSE, 1, fp32),
                cb(CB_WEIGHT, 1, ttnn.bfloat16),
                cb(CB_WEIGHT_PAGE, TILES, ttnn.bfloat16),
                cb(CB_OUT, TILES, out.dtype),
                cb_descriptor(CB_HEADERS, 4, everywhere, HEADER_BYTES, ttnn.uint32),
            ],
        )
