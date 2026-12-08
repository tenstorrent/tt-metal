# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""``kv_host``: bytes between pinned host memory and a chip's DRAM, moved by the chip (the host tier of the KV
store: a conversation's frames parked in host memory and pulled back).

The host side is a ``ttnn.host_pinned.HostPinnedRegion``: host memory pinned for every chip and mapped to each
chip's NOC through its PCIe core. On every chip ``lanes`` cores each run ``kernels/kv_host_reader.cpp`` and
``kernels/kv_host_writer.cpp`` through a circular buffer: PULL reads the region and writes a DRAM bank, PUSH the
reverse. No fabric, no host thread in the data path.

This file is the link alone, for measuring it: the DRAM side is a plain interleaved tensor of ``packet``-byte pages
(page p on bank p % 8, a bank's pages in order). Lane (bank b, index j) owns ``lane_bytes`` of bank b's bytes from
``j * lane_bytes`` and the same number of host bytes from ``host_base + (b * lanes_per_bank + j) * lane_bytes``.
"""

from __future__ import annotations


import numpy as np
import torch

import ttnn
from models.experimental.hy4_preview.fused.kv_store.device import INCLUDE, KERNEL_DIR, core_set

host_pinned = ttnn._ttnn.host_pinned  # HostPinnedRegion, pinning_parameters
BANKS = 8
PACKET = 16384  # one NOC burst on Blackhole (NOC_MAX_BURST_SIZE); also the tensor's page
MODE_NO_DRAM, MODE_NO_HOST = 1, 2
CB_DATA = 0


def dram_tensor(mesh_device, nbytes: int):
    """A zeroed interleaved DRAM tensor of ``nbytes`` per chip in pages of PACKET bytes."""
    assert nbytes % (PACKET * BANKS) == 0, nbytes
    t = ttnn.from_torch(
        torch.zeros(1, 1, nbytes // PACKET, PACKET // 4, dtype=torch.int32),
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh_device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    assert t.buffer_aligned_page_size() == PACKET, t.buffer_aligned_page_size()
    return t


def bank_streams(tensor, device_index: int = 0) -> np.ndarray:
    """The tensor of one chip as its bytes bank by bank: uint8 [8, bytes on a bank]."""
    host = ttnn.to_torch(ttnn.get_device_tensors(tensor)[device_index]).to(torch.int32).numpy()
    pages = host.reshape(-1, PACKET // 4).view(np.uint8).reshape(-1, PACKET)
    return np.stack([pages[b::BANKS].reshape(-1) for b in range(BANKS)])


class HostLink:
    def __init__(
        self,
        mesh_device,
        region,
        tensor,
        lanes: int = 8,
        lane_bytes: int | None = None,
        depth: int = 2,
        capacity: int = 8,
        passes: int = 1,
        mode: int = 0,
        coords=None,
        host_base=None,
        swap_nocs: bool = False,
    ):
        """``lanes``: cores a chip (lane i on bank i % 8). ``lane_bytes``: bytes a lane moves a pass (default: all
        of its share of the bank). ``host_base``: {coord: byte offset into the region} (default 0 for every chip:
        every chip pulls the same bytes; pushes then need one chip or disjoint bases)."""
        self.mesh_device, self.region, self.tensor = mesh_device, region, tensor
        rows, cols = tuple(mesh_device.shape)
        self.coords = (
            [(r, c) for r in range(rows) for c in range(cols)] if coords is None else [tuple(c) for c in coords]
        )
        self.lanes = lanes
        self.per_bank = -(-lanes // BANKS)
        pages = tensor.shape[2]
        bank_bytes = pages // BANKS * PACKET
        share = bank_bytes // self.per_bank // PACKET * PACKET
        self.lane_bytes = share if lane_bytes is None else lane_bytes
        assert 0 < self.lane_bytes <= share and self.lane_bytes % PACKET == 0, (self.lane_bytes, share)
        self.share = share
        self.depth, self.capacity, self.passes, self.mode = depth, capacity, passes, mode
        self.host_base = {c: 0 for c in self.coords} if host_base is None else dict(host_base)
        self.swap_nocs = swap_nocs
        grid = mesh_device.compute_with_storage_grid_size()
        self.placed = [(i // BANKS, i % BANKS) for i in range(lanes)]  # lane i: bank i % 8 on core (j, bank)
        assert all(x < grid.x and y < grid.y for x, y in self.placed), (self.placed[-1], grid)
        need = max(self.host_base.values()) + self.host_bytes()
        assert need <= region.size, f"{need} host bytes for a region of {region.size}"
        self._desc = {}

    def host_bytes(self) -> int:
        """Host bytes one chip touches a pass (a hole after the lanes of a bank that has fewer than per_bank)."""
        return (
            BANKS * self.per_bank * self.lane_bytes
            if self.lanes >= BANKS
            else self.lanes * self.per_bank * self.lane_bytes
        )

    def moved(self) -> int:
        """Bytes one chip moves a launch."""
        return self.lanes * self.lane_bytes * self.passes

    def host_offset(self, coord, lane: int) -> int:
        j, bank = lane // BANKS, lane % BANKS
        return self.host_base[coord] + (bank * self.per_bank + j) * self.lane_bytes

    def program(self, coord, pull: bool):
        enc, addr = self.region.noc_addr(ttnn.MeshCoordinate(*coord))
        cores = core_set(self.placed)
        named = [
            ("cb_data", CB_DATA),
            ("packet_bytes", PACKET),
            ("capacity", self.capacity),
            ("depth", self.depth),
            ("pull", int(pull)),
            ("mode", self.mode),
        ]
        rt = ttnn.RuntimeArgs()
        for lane, (x, y) in enumerate(self.placed):
            j, bank = lane // BANKS, lane % BANKS
            host = addr + self.host_offset(coord, lane)
            rt[x][y] = [bank, j * self.share, host & 0xFFFFFFFF, host >> 32]
        common = [self.lane_bytes // PACKET, self.tensor.buffer_address(), enc, self.passes]
        nocs = (ttnn.NOC.NOC_1, ttnn.NOC.NOC_0) if self.swap_nocs else (ttnn.NOC.NOC_0, ttnn.NOC.NOC_1)
        kernels = [
            ttnn.KernelDescriptor(
                kernel_source=KERNEL_DIR + source,
                core_ranges=cores,
                compile_time_args=[],
                named_compile_time_args=named,
                runtime_args=rt,
                common_runtime_args=common,
                config=ttnn.DataMovementConfigDescriptor(processor=processor, noc=noc),
                compiler_include_paths=INCLUDE,
            )
            for source, processor, noc in (
                ("kv_host_reader.cpp", ttnn.DataMovementProcessor.RISCV_1, nocs[0]),
                ("kv_host_writer.cpp", ttnn.DataMovementProcessor.RISCV_0, nocs[1]),
            )
        ]
        cb = ttnn.CBDescriptor(
            total_size=PACKET * self.capacity,
            core_ranges=cores,
            format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=CB_DATA, data_format=ttnn.uint8, page_size=PACKET)
            ],
        )
        return ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=[cb])

    def descriptor(self, pull: bool):
        if pull not in self._desc:
            mesh_desc = ttnn.MeshProgramDescriptor()
            for coord in self.coords:
                one = ttnn.MeshCoordinateRange(ttnn.MeshCoordinate(*coord), ttnn.MeshCoordinate(*coord))
                mesh_desc[one] = self.program(coord, pull)
            self._desc[pull] = mesh_desc
        return self._desc[pull]

    def compile(self, pull: bool):
        ttnn.experimental.prepare_generic_op([self.tensor, self.tensor], self.descriptor(pull))

    def pull(self):
        """Host region -> DRAM."""
        return ttnn.generic_op([self.tensor, self.tensor], self.descriptor(True))

    def push(self):
        """DRAM -> host region."""
        return ttnn.generic_op([self.tensor, self.tensor], self.descriptor(False))
