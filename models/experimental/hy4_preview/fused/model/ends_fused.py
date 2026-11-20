# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The ends of a decode step as programs of this piece (PLAN.md section 46), in place of the ttnn modules of ends.py:

    EndsIn    (root chip only, before layer 0's P1) token ids -> their embedding rows as the iHC site's F tensor, the
              streams zeroed, the coefficient page "post = 1": P1(post=True) of layer 0 then leaves the 4 streams
              equal to the embedding row. kernels/ends_in.cpp on the root's site cores; data movement only.

Token ids live in DRAM (L1 does not survive a prefill pass): 16 uint32 per tensor, words 0..7 the 8 rows. A launch
names the tensor it reads (``ids``) and a second one of forced ids (``force``: word r = id | 1 << 31 takes row r's
token from the host instead of the fed-back one; 0: not forced).
"""

from __future__ import annotations

from pathlib import Path

import torch

import ttnn
from models.experimental.hy4_preview.fused.ihc_site import layout as ihc_layout
from models.experimental.hy4_preview.fused.layer_common import transport as tp

KERNEL_DIR = Path(__file__).resolve().parent / "kernels"
ROWS = 8
PIECE = 32  # bytes: 16 BF16 values, one face-row half of an [8, 32] row tile
PAGE = 4096  # an fp32 page of the site
ID_WORDS = 16  # a 64-byte page
FORCED = 1 << 31
CB_SCRATCH = 0


def id_tensor(mesh_device, ids=None):
    """A DRAM tensor of 16 uint32 on every chip (the root's is the one that is used): words 0..7 the rows' ids."""
    t = ttnn.from_torch(
        torch.zeros(1, ID_WORDS, dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh_device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    if ids is not None:
        write_ids(t, ids)
    return t


def write_ids(tensor, ids, forced=False):
    """ids: up to 8 ints (None: leave the word 0). forced: mark every given id as a forced one."""
    words = torch.zeros(1, ID_WORDS, dtype=torch.int64)
    for r, v in enumerate(ids):
        if v is not None:
            words[0, r] = int(v) | (FORCED if forced else 0)
    words = torch.where(words >= 1 << 31, words - (1 << 32), words).to(torch.int32)
    ttnn.copy_host_to_device_tensor(ttnn.from_torch(words, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT), tensor)


def read_ids(tensor, chip=0):
    words = ttnn.to_torch(ttnn.get_device_tensors(tensor)[chip]).to(torch.int64).flatten() & 0xFFFFFFFF
    return [int(v) for v in words[:ROWS]]


class EndsIn:
    """``stack``: the Stack whose site this writes (its F, streams and coefficient page). ``table``: the embedding
    table [vocab, hidden], BF16 values (a torch tensor; any float dtype), or a device tensor made by ``table_tensor``.
    """

    def __init__(self, stack, table):
        self.st, self.mesh = stack, stack.mesh
        site = stack.site
        self.site = site
        K, C = site.K, site.C
        assert K % 2 == 0 and (K // 2) % ROWS == 0, f"{K} site cores: each half must hold the 8 token rows"
        self.tiles = C // 32 // K  # 32-column tiles of an F shard
        self.shard = self.tiles * 2 * ROWS * PIECE  # bytes of a core's F shard
        self.half = K // 2
        self.slice = self.half * self.tiles * 2 * PIECE  # bytes of a token's row one core moves
        self.row_bytes = 2 * C
        assert self.slice * 2 == self.row_bytes
        self.table = table if isinstance(table, ttnn.Tensor) else self.table_tensor(self.mesh, table)
        self.vocab = int(self.table.shape[0])
        assert int(self.table.shape[1]) == C
        # the constants: X_PAGES zero pages, then the coefficient page with post = 1 for every row and stream
        coef = ihc_layout.coef_to_page(torch.zeros(ROWS, 4), torch.ones(ROWS, 4), site.lanes)
        consts = torch.cat([torch.zeros(32, 32 * site.px), coef], dim=1)
        self.consts = ttnn.from_torch(
            consts.reshape(1, 1, 32, -1), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        self.no_force = id_tensor(self.mesh)
        ttnn.synchronize_device(self.mesh)

    @staticmethod
    def table_tensor(mesh_device, table: torch.Tensor):
        """[vocab, hidden] -> BF16 row-major in DRAM: one page per token (its row whole, in one bank)."""
        return ttnn.from_torch(
            table, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh_device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

    def assignment(self):
        """Per site core k: (token row, byte offset of its slice in the token's table row, the site cores it writes
        to in the order of their hidden columns). Core k moves the columns of the half it is not in."""
        out = []
        for k in range(self.site.K):
            other = 0 if k >= self.half else self.half
            out.append((k % ROWS, other * self.tiles * 2 * PIECE, list(range(other, other + self.half))))
        return out

    def program(self, ids, force=None):
        """(io tensors, MeshProgramDescriptor): the root alone. ids / force: id tensors (id_tensor)."""
        site, st = self.site, self.st
        force = force if force is not None else self.no_force
        streams, coef, f = st.a.streams, site.coef, st.a.f
        ct = list(ttnn.TensorAccessorArgs(self.table).get_compile_time_args())
        ct += list(ttnn.TensorAccessorArgs(ids).get_compile_time_args())
        ct += list(ttnn.TensorAccessorArgs(self.consts).get_compile_time_args())
        ct += [CB_SCRATCH, site.px, self.slice, self.half, self.tiles, self.row_bytes, self.vocab]
        rt = ttnn.RuntimeArgs()
        xy = [n.x | (n.y << 16) for n in site.noc]
        for k, (core, (row, offset, peers)) in enumerate(zip(site.cores, self.assignment())):
            rt[core.x][core.y] = [
                row, offset, self.table.buffer_address(), ids.buffer_address(), force.buffer_address(),
                self.consts.buffer_address(), streams.buffer_address(), coef.buffer_address(), f.buffer_address(),
            ] + [xy[p] for p in peers]
        kernel = ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "ends_in.cpp"),
            core_ranges=site.grid,
            compile_time_args=ct,
            runtime_args=rt,
            defines=[],
            config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_0),
        )
        scratch = ttnn.CBDescriptor(
            total_size=64 + 2 * 4 * ID_WORDS + self.slice,
            core_ranges=site.grid,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=CB_SCRATCH, data_format=ttnn.uint32, page_size=64 + 2 * 4 * ID_WORDS + self.slice)],
        )
        desc = ttnn.ProgramDescriptor(kernels=[kernel], semaphores=[], cbs=[scratch])
        mesh_desc = ttnn.MeshProgramDescriptor()
        root = ttnn.MeshCoordinate(*st.topo.root)
        mesh_desc[ttnn.MeshCoordinateRange(root, root)] = desc
        return [self.table, ids, force, self.consts, streams, coef, f], mesh_desc

    def launch(self, ids, force=None):
        io, desc = self.program(ids, force)
        (ttnn.experimental.prepare_generic_op if tp.is_mock() else ttnn.generic_op)(io, desc)

    def host_f(self, table: torch.Tensor, tokens) -> torch.Tensor:
        """What F must hold after a launch: the rows of ``tokens`` [8, hidden] (BF16 values as fp32)."""
        return table[torch.as_tensor(list(tokens), dtype=torch.long)].float()
