# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""``kv_park``: frames of the KV store parked in host memory and pulled back, moved by the chips (the host tier:
a conversation that leaves the pool keeps its rows instead of being prefilled again).

``copy.py`` with one side of the copy behind the chip's PCIe core. A chip parks ITS bytes of a frame (one 32-row
shard a bank, layer slot and kind: 14.8 MB for 78 latent + 21 index-key slots) in host memory pinned for that chip
alone; no fabric, no host thread in the data path.

    host = HostFrames(mesh_device, frame_bytes(kinds), regions=2)        # 2 GiB a chip: 144 host frames
    park = KvPark(mesh_device, [(pool_latent, latent_geometry), (pool_index, index_geometry)], host)
    park.set_plan([(latent frame number, index frame number, host frame), ...])
    park.push()                                                           # cache tensors -> host frames
    park.pull()                                                           # host frames -> cache tensors

Host memory: without an IOMMU that translates the driver pins only physically contiguous memory, so the host tier is
made of REGIONS of one 1 GiB huge page, each pinned on its own for one chip (one of the chip's outbound PCIe windows
a region). A host frame is (region, index in the region); the kernels take it as one word (``HostFrames.word``).
The layout of a host frame is ``kernels/kv_park.hpp``'s: bank-major, inside a bank kind after kind, slot after slot.
"""

from __future__ import annotations

import numpy as np
import torch

import ttnn
from models.experimental.hy4_preview.fused.kv_store import frames as fr
from models.experimental.hy4_preview.fused.kv_store.copy import KvCopy
from models.experimental.hy4_preview.fused.kv_store.device import INCLUDE, KERNEL_DIR, core_set

PLAN_WORDS = 512  # kernels/kv_park.hpp
PLAN_HEADER = 2
ENTRY_WORDS = 3
MAX_FRAMES = (PLAN_WORDS - PLAN_HEADER) // ENTRY_WORDS
MAX_KINDS = 2
MAX_REGIONS = 16
MODE_NO_DRAM, MODE_NO_HOST = 1, 2
CB_PLAN_READER, CB_PLAN_WRITER, CB_DATA = 0, 1, 2
GIB = 1 << 30


def bank_bytes(kinds) -> int:
    """Bytes of one bank's part of a host frame; ``kinds``: the ``frames.Kind`` in the plan's order."""
    return sum(k.layers * k.shard_bytes for k in kinds)


def frame_bytes(kinds) -> int:
    """Bytes of one host frame on one chip."""
    return fr.BANKS * bank_bytes(kinds)


def host_offsets(kinds) -> list[int]:
    """Where each kind's slots start inside a bank's part of a host frame."""
    out, at = [], 0
    for k in kinds:
        out.append(at)
        at += k.layers * k.shard_bytes
    return out


class HostFrames:
    """Host memory of the host tier: per chip ``regions`` regions of ``region_bytes`` (1 GiB huge pages), each
    pinned for that chip alone and mapped to its NOC. ``frames`` host frames, numbered alike on every chip: host
    frame h of a conversation frame holds each chip's own bytes of it."""

    def __init__(self, mesh_device, frame_bytes: int, regions: int = 1, coords=None, region_bytes: int = GIB):
        assert 1 <= regions <= MAX_REGIONS and frame_bytes % 64 == 0
        self.mesh_device, self.frame_bytes, self.region_bytes = mesh_device, frame_bytes, region_bytes
        rows, cols = tuple(mesh_device.shape)
        self.coords = (
            [(r, c) for r in range(rows) for c in range(cols)] if coords is None else [tuple(c) for c in coords]
        )
        self.per_region = region_bytes // frame_bytes
        assert self.per_region >= 1, (region_bytes, frame_bytes)
        self.count = regions
        self.frames = regions * self.per_region
        self.regions = {coord: [self._region(coord) for _ in range(regions)] for coord in self.coords}
        self._views = {}

    def _region(self, coord):
        pinned = ttnn._ttnn.host_pinned.HostPinnedRegion
        return pinned(self.mesh_device, self.region_bytes, 30, [ttnn.MeshCoordinate(*coord)])

    def word(self, frame: int) -> int:
        """The plan word of host frame ``frame``."""
        assert 0 <= frame < self.frames, (frame, self.frames)
        return (frame // self.per_region) << 16 | frame % self.per_region

    def addresses(self, coord) -> tuple[int, list[int]]:
        """(PCIe core XY encoding, [PCIe address of each region's byte 0]) as chip ``coord`` reaches them."""
        pairs = [r.noc_addr(ttnn.MeshCoordinate(*coord)) for r in self.regions[coord]]
        assert len({enc for enc, _ in pairs}) == 1, pairs
        return pairs[0][0], [addr for _, addr in pairs]

    def view(self, coord, frame: int) -> np.ndarray:
        """Chip ``coord``'s bytes of host frame ``frame`` (uint8, no copy)."""
        r, i = divmod(frame, self.per_region)
        key = (coord, r)
        if key not in self._views:
            self._views[key] = self.regions[coord][r].numpy()
        return self._views[key][i * self.frame_bytes : (i + 1) * self.frame_bytes]

    def bytes_pinned(self) -> int:
        return len(self.coords) * self.count * self.region_bytes

    def release(self) -> None:
        """Unpin and free now (before the device closes)."""
        self._views.clear()
        for regions in self.regions.values():
            for region in regions:
                region.release()
        self.regions = {}


class _NoHost:
    """The mock has no driver to pin with: addresses of nothing, for compiling."""

    def __init__(self, frame_bytes: int, regions: int = 1, region_bytes: int = GIB):
        self.frame_bytes, self.count, self.per_region = frame_bytes, regions, region_bytes // frame_bytes
        self.frames = regions * self.per_region

    word = HostFrames.word

    def addresses(self, coord):
        return 0, [0] * self.count


class KvPark:
    def __init__(
        self,
        mesh_device,
        kinds,
        host,
        lanes: int = 1,
        depth: int = 2,
        capacity: int = 4,
        mode: int = 0,
        coords=None,
    ):
        """``kinds``: up to two (cache tensor, its geometry). ``host``: the ``HostFrames``. ``lanes``: cores a DRAM
        bank (lane x of bank y on logical core (x, y)); the link bounds the rate from one lane a bank on."""
        assert 1 <= len(kinds) <= MAX_KINDS and 1 <= depth < capacity
        self.mesh_device, self.kinds, self.host = mesh_device, list(kinds), host
        self.lanes, self.depth, self.capacity, self.mode = lanes, depth, capacity, mode
        rows, cols = tuple(mesh_device.shape)
        self.coords = (
            [(r, c) for r in range(rows) for c in range(cols)] if coords is None else [tuple(c) for c in coords]
        )
        grid = mesh_device.compute_with_storage_grid_size()
        assert lanes <= grid.x and fr.BANKS <= grid.y, (lanes, grid)
        self.placed = {bank: [(lane, bank) for lane in range(lanes)] for bank in range(fr.BANKS)}
        kind_list = [g.kind for _, g in self.kinds]
        self.bank_bytes, self.frame_bytes = bank_bytes(kind_list), frame_bytes(kind_list)
        assert host.frame_bytes == self.frame_bytes, (host.frame_bytes, self.frame_bytes)
        self.offsets = host_offsets(kind_list)
        self.page = max(k.shard_bytes // KvCopy.packets(k) for k in kind_list)
        self.plan = ttnn.from_torch(
            torch.zeros(1, 1, 1, PLAN_WORDS, dtype=torch.int32),
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh_device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        assert self.plan.buffer_aligned_page_size() == PLAN_WORDS * 4
        self.entries = []
        self._desc = {}

    def set_plan(self, entries) -> None:
        """``entries``: (device frame of kind 0, of kind 1, host frame) of the next launches. A device frame number
        is what the tensor's geometry multiplies (``frames.Store.number``); with one kind the middle value is not
        read."""
        entries = [(int(a), int(b), int(h)) for a, b, h in entries]
        assert len(entries) <= MAX_FRAMES, f"{len(entries)} frames: at most {MAX_FRAMES} a launch"
        assert len({h for _, _, h in entries}) == len(entries), "a host frame appears twice"
        assert len({a for a, _, _ in entries}) == len(entries), "a device frame appears twice"
        host = torch.zeros(PLAN_WORDS, dtype=torch.int32)
        host[0] = len(entries)
        if entries:
            words = [(a, b, self.host.word(h)) for a, b, h in entries]
            host[PLAN_HEADER : PLAN_HEADER + ENTRY_WORDS * len(entries)] = torch.tensor(
                words, dtype=torch.int32
            ).reshape(-1)
        t = ttnn.from_torch(host.reshape(1, 1, 1, PLAN_WORDS), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT)
        ttnn.copy_host_to_device_tensor(t, self.plan)
        self.entries = entries

    def bytes_per_chip(self, frames: int | None = None) -> int:
        return (len(self.entries) if frames is None else frames) * self.frame_bytes

    def program(self, coord, pull: bool):
        flat = [c for bank in range(fr.BANKS) for c in self.placed[bank]]
        cores = core_set(flat)
        enc, regions = self.host.addresses(coord)
        named = [
            ("kinds", len(self.kinds)),
            ("depth", self.depth),
            ("capacity", self.capacity),
            ("page_bytes", self.page),
            ("pull", int(pull)),
            ("mode", self.mode),
            ("frame_bytes", self.frame_bytes),
            ("bank_bytes", self.bank_bytes),
            ("cb_plan_reader", CB_PLAN_READER),
            ("cb_plan_writer", CB_PLAN_WRITER),
            ("cb_data", CB_DATA),
        ]
        addr = [0] * MAX_KINDS
        names = ["shard_bytes", "packets", "slots", "dev_frame", "dev_slot", "host_offset"]
        for k in range(MAX_KINDS):
            if k < len(self.kinds):
                tensor, g = self.kinds[k]
                kind = g.kind
                values = [
                    kind.shard_bytes,
                    KvCopy.packets(kind),
                    kind.layers,
                    g.frame_base(1),
                    g.slot_bytes(1),
                    self.offsets[k],
                ]
                addr[k] = tensor.buffer_address()
            else:
                values = [64, 1, 0, 0, 0, 0]
            named += [(f"k{k}_{n}", v) for n, v in zip(names, values)]

        def cb(index, page, pages):
            return ttnn.CBDescriptor(
                total_size=page * pages,
                core_ranges=cores,
                format_descriptors=[
                    ttnn.CBFormatDescriptor(buffer_index=index, data_format=ttnn.uint8, page_size=page)
                ],
            )

        cbs = [
            cb(CB_PLAN_READER, PLAN_WORDS * 4, 1),
            cb(CB_PLAN_WRITER, PLAN_WORDS * 4, 1),
            cb(CB_DATA, self.page, self.capacity),
        ]
        rt = ttnn.RuntimeArgs()
        for bank in range(fr.BANKS):
            for lane, (x, y) in enumerate(self.placed[bank]):
                rt[x][y] = [bank, lane, self.lanes]
        common = [self.plan.buffer_address()] + addr + [enc]
        for a in regions:
            common += [a & 0xFFFFFFFF, a >> 32]
        plan_ct = list(ttnn.TensorAccessorArgs(self.plan).get_compile_time_args())
        kernels = [
            ttnn.KernelDescriptor(
                kernel_source=KERNEL_DIR + source,
                core_ranges=cores,
                compile_time_args=plan_ct,
                named_compile_time_args=named,
                runtime_args=rt,
                common_runtime_args=common,
                config=ttnn.DataMovementConfigDescriptor(processor=processor, noc=noc),
                compiler_include_paths=INCLUDE,
            )
            for source, processor, noc in (
                ("kv_park_reader.cpp", ttnn.DataMovementProcessor.RISCV_1, ttnn.NOC.NOC_0),
                ("kv_park_writer.cpp", ttnn.DataMovementProcessor.RISCV_0, ttnn.NOC.NOC_1),
            )
        ]
        return ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)

    def descriptor(self, pull: bool):
        """One program a chip: the regions' addresses are the chip's own."""
        if pull not in self._desc:
            mesh_desc = ttnn.MeshProgramDescriptor()
            for coord in self.coords:
                one = ttnn.MeshCoordinateRange(ttnn.MeshCoordinate(*coord), ttnn.MeshCoordinate(*coord))
                mesh_desc[one] = self.program(coord, pull)
            self._desc[pull] = mesh_desc
        return self._desc[pull]

    def io(self):
        tensors = [self.plan] + [t for t, _ in self.kinds]
        return tensors if len(tensors) >= 2 else tensors + [self.plan]

    def compile(self):
        for pull in (True, False):
            ttnn.experimental.prepare_generic_op(self.io(), self.descriptor(pull))

    def pull(self):
        """Host frames -> cache tensors."""
        return ttnn.generic_op(self.io(), self.descriptor(True))

    def push(self):
        """Cache tensors -> host frames."""
        return ttnn.generic_op(self.io(), self.descriptor(False))


# ---------------------------------------------------------------------------------------------------------------
# Host views of a host frame (tests, and the disk tier: a host frame is what a file holds)
# ---------------------------------------------------------------------------------------------------------------
def shard_view(view: np.ndarray, kinds, k: int, bank: int, layer: int) -> np.ndarray:
    """The shard of (kind k, layer) in ``bank``'s part of a host frame ``view`` (one chip's bytes)."""
    kind = kinds[k]
    at = bank * bank_bytes(kinds) + host_offsets(kinds)[k] + layer * kind.shard_bytes
    return view[at : at + kind.shard_bytes]
