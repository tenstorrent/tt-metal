# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Measurement only: a chip's DRAM read rate with nothing behind the readers (kernels/stream_only.cpp), for a
placement given as [(bank, noc, (x, y) logical, share of the bank's bytes)] (the form of links.py). Every reader
streams its share of ``bank_bytes`` from its own range of its bank with the expert streamers' read pattern and
leaves its wall clock at its first read and after its last block. One chip: a ``device``, or a mesh device (the
same program then runs on every chip: no fabric, every chip on its own)."""

from __future__ import annotations

import os
from pathlib import Path

import torch

import ttnn

from ..moe import layout as L
from ..moe.program import _crs

KERNEL_DIR = Path(__file__).parent / "kernels"
MOCK = bool(os.environ.get("TT_METAL_MOCK_CLUSTER_DESC_PATH"))
CYCLE_US = 1.0 / 1350  # the wall clock counts AICLK cycles (1350 MHz)
STAMP_WORDS = 8


class StreamOnly:
    def __init__(self, device, region_bytes=4 << 20, pkt=13824, n_pk=4, ring=3, extra=1):
        """region_bytes: bytes of the stream per bank (the readers' ranges are cut from it)."""
        assert pkt % 576 == 0 and pkt % 64 == 0, "a packet: whole BFP4 tiles and whole 64-byte words"
        self.device = device
        self.pkt, self.n_pk, self.ring, self.extra = pkt, n_pk, ring, extra
        self.block = pkt * n_pk
        grid = device.compute_with_storage_grid_size()
        self.grid = (grid.x, grid.y)
        tiles = -(-region_bytes // self.block) * (self.block // L.BFP4_TILE_BYTES)
        self.region = tiles * L.BFP4_TILE_BYTES
        self.w = ttnn.from_torch(
            torch.zeros(1, 1, tiles * L.TILE, L.BANKS * L.TILE),
            dtype=ttnn.bfloat4_b,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=L.stream_memory_config(tiles * L.TILE),
        )
        self.grid_crs = ttnn.CoreRangeSet(
            [ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))]
        )
        self.stamps = ttnn.from_torch(
            torch.zeros(grid.x * grid.y, STAMP_WORDS, dtype=torch.int32),
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=device,
            memory_config=ttnn.MemoryConfig(
                ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
                ttnn.BufferType.L1,
                ttnn.ShardSpec(self.grid_crs, [1, STAMP_WORDS], ttnn.ShardOrientation.ROW_MAJOR),
            ),
        )

    def plan(self, readers, bank_bytes):
        """Per reader (bank, noc, core, first byte, span, blocks, vc): a bank's readers get disjoint ranges of the
        region (as many whole blocks as fit, at least one) and round(share * bank_bytes / block) blocks to read."""
        by_bank = {}
        for r in readers:
            by_bank.setdefault(r[0], []).append(r)
        out = []
        for bank, rs in sorted(by_bank.items()):
            span = max(1, self.region // len(rs) // self.block) * self.block
            assert span * len(rs) <= self.region, "the region is too small for this many readers"
            vcs = []
            for i, (_, noc, core, share) in enumerate(rs):
                vc = (bank + i) & 0x3
                for j in range(i):
                    if rs[j][2][1] == core[1] and rs[j][1] == noc and vcs[j] == vc:
                        vc = (vc + 1) & 0x3
                vcs.append(vc)
                blocks = max(1, round(share * bank_bytes / self.block))
                out.append((bank, noc, tuple(core), i * span, span, blocks, vc))
        cores = [p[2] for p in out]
        assert len(cores) == len(set(cores)), "a core reads for two banks"
        return out

    def descriptor(self, plan):
        kernels = []
        cores = [ttnn.CoreCoord(*p[2]) for p in plan]
        cb = ttnn.CBDescriptor(
            total_size=self.block * self.ring,
            core_ranges=_crs(cores),
            format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.bfloat4_b, page_size=L.BFP4_TILE_BYTES)
            ],
        )
        ct = [0, self.pkt, self.n_pk, self.ring, self.extra, self.stamps.buffer_address()]
        for noc, cfg_noc in ((0, ttnn.NOC.NOC_0), (1, ttnn.NOC.NOC_1)):
            mine = [p for p in plan if p[1] == noc]
            if not mine:
                continue
            rt = ttnn.RuntimeArgs()
            for bank, _, (x, y), first, span, blocks, vc in mine:
                rt[x][y] = [bank, self.w.buffer_address(), first, span, blocks, vc]
            kernels.append(
                ttnn.KernelDescriptor(
                    kernel_source=str(KERNEL_DIR / "stream_only.cpp"),
                    core_ranges=_crs([ttnn.CoreCoord(*p[2]) for p in mine]),
                    compile_time_args=ct,
                    runtime_args=rt,
                    config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_1, noc=cfg_noc),
                )
            )
        return ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=[cb])

    def run(self, plan):
        """One launch; returns per chip {core: (t0, t1)} in wall-clock cycles (a list with one entry on a device)."""
        program = self.descriptor(plan)
        io = [self.w, self.stamps]
        if MOCK:
            ttnn.experimental.prepare_generic_op(io, program)
            return None
        ttnn.generic_op(io, program)
        ttnn.synchronize_device(self.device)
        return self.read(plan)

    def read(self, plan):
        chips = ttnn.get_device_tensors(self.stamps) if hasattr(self.device, "get_num_devices") and self.device.get_num_devices() > 1 else [self.stamps]
        out = []
        for t in chips:
            words = ttnn.to_torch(t).reshape(-1, STAMP_WORDS).to(torch.int64) & 0xFFFFFFFF
            out.append({p[2]: tuple(int(v) for v in words[p[2][1] * self.grid[0] + p[2][0], :4]) for p in plan})
        return out

    def rates(self, plan, stamps):
        """One chip's stamps -> dict: GB/s of the chip over the stream (all bytes / the time from the first
        reader's first read to the last reader's end, by the chip's wall clock), the same per bank, the slowest and
        fastest bank, the spread of the readers' first reads (us), the stream's duration (us)."""
        t0 = min(s[0] for s in stamps.values())
        dur = lambda t: ((t - t0) & 0xFFFFFFFF) * CYCLE_US
        total = sum(p[5] for p in plan) * self.block
        end = max(dur(s[1]) for s in stamps.values())
        banks = {}
        for p in plan:
            b = banks.setdefault(p[0], [0, 0.0])
            b[0] += p[5] * self.block
            b[1] = max(b[1], dur(stamps[p[2]][1]))
        per_bank = {b: v[0] / v[1] / 1e3 for b, v in banks.items()}
        own_us = [((stamps[p[2]][1] - stamps[p[2]][0]) & 0xFFFFFFFF) * CYCLE_US for p in plan]
        own = [p[5] * self.block / us / 1e3 for p, us in zip(plan, own_us)]
        return {
            # (each reader by its own clock only: all bytes / the longest reader; equal to "gbs" when the cores'
            # clocks agree and the readers start together)
            "gbs_own": total / max(own_us) / 1e3,
            "gbs": total / end / 1e3,
            "us": end,
            "mb": total / 1e6,
            "bank_gbs": per_bank,
            "bank_min": min(per_bank.values()),
            "bank_max": max(per_bank.values()),
            "start_spread_us": max(dur(s[0]) for s in stamps.values()),
            "reader_gbs_min": min(own),
            "reader_gbs_max": max(own),
        }
