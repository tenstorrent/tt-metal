# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The device sampler: exact temperature / top-k (to 64) / top-p / seeded sampling, one program, after the LM head.

Input: the LM head's output where it is, fp32 tiles in the L1 of the cores that computed it, rows = users. Output: a
uint32 token per row, the same on every chip, in `tokens` (L1 of the hub core). The rule is tt/sampling_ref.py's, bit
for bit. Design and measurements: serve/SAMPLER.md. Kernels: tt/kernels/sampler.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

import ttnn

from .sampling_ref import MAX_TOP_K, SOFTCAP, RowParams

KERNELS = Path(__file__).parent / "kernels/sampler"
DATA, MAXIMA, LIST = 512, 256, 8 * MAX_TOP_K


class Sampler:
    """logits_cores: [(x, y)] of the cores holding logits, ascending ids; tiles, first_id: per core.
    vocab_chip: ids per chip (chip c starts at c * vocab_chip); vocab: ids at or above it are padding (whole tiles).
    owners: one core per row; hub: one core. All of these cores are distinct. face_rows: rows of a tile (16 or 8)."""

    def __init__(self, mesh, *, logits_cores, tiles, first_id, vocab_chip, vocab, owners, hub, face_rows=16,
                 softcap=SOFTCAP, share=None, tile_rows=None, places=16):  # fmt: skip
        """share: a Sampler of at least as many rows on the same cores, whose data buffers this one uses too (never two at once);
        tile_rows: of a tile of four faces, the rows of a face pair are the sampler's; places: words of `tokens`"""
        assert len({*logits_cores, *owners, hub}) == len(logits_cores) + len(owners) + 1, "cores overlap"
        assert max(tiles) <= 64 and vocab % 32 == 0 and list(first_id) == sorted(first_id)
        self.mesh, self.rows, self.softcap = mesh, len(owners), softcap
        self.cores, self.tiles, self.first_id = list(logits_cores), list(tiles), list(first_id)
        self.owners, self.hub, self.face = list(owners), hub, face_rows * 64
        self.stride = 128 * (tile_rows or face_rows)
        self.vocab_chip, self.vocab = vocab_chip, vocab
        n = len(self.cores)
        self.scan_mem, self.owner_mem, self.hub_mem = (self._l1(c, DATA) for c in (self.cores, self.owners, [hub]))  # control words
        self.data = share.data if share else [
            self._l1(self.cores, self.rows * MAXIMA), self._l1(self.owners, n * MAXIMA + 128 * MAX_TOP_K + 5 * LIST),
            self._l1([hub], 2 * 4 * self.rows * LIST)]  # fmt: skip
        assert not share or (share.cores == self.cores and share.owners[: self.rows] == self.owners and share.hub == hub)
        self.params = self._l1(self.owners, 32)
        self.positions = self._l1(self.owners, 16, fill=-1)
        self.tokens = self._l1([hub], 4 * places)

    @staticmethod
    def _grid(cores):
        return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(*c), ttnn.CoreCoord(*c)) for c in cores])

    def _l1(self, cores, nbytes, fill=0):
        words = -(-nbytes // 16) * 4
        mem = ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(self._grid(cores), [1, words], ttnn.ShardOrientation.ROW_MAJOR),
        )
        host = torch.full((1, 1, len(cores), words), fill, dtype=torch.int32)
        return ttnn.from_torch(host, dtype=ttnn.uint32 if fill == 0 else ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT,
                               device=self.mesh, memory_config=mem, mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh))  # fmt: skip

    def _shard_order(self, cores):
        """Row i of a sharded tensor lies on the i-th core of the grid's row-major order: -> that row for each core."""
        order = [(c.x, c.y) for c in ttnn.corerange_to_cores(self._grid(cores), None, True)]
        return [order.index(tuple(c)) for c in cores]

    def _write(self, tensor, rows: np.ndarray):
        host = np.zeros((1, 1, *rows.shape), rows.dtype)
        host[0, 0, self._shard_order(self.owners)] = rows
        t = ttnn.from_torch(torch.from_numpy(host.astype(np.int64)).to(torch.int32) if rows.dtype != np.uint32
                            else torch.from_numpy(host.view(np.int32)), dtype=tensor.dtype,
                            layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh))  # fmt: skip
        ttnn.copy_host_to_device_tensor(t, tensor)

    def set_params(self, params: list[RowParams]):
        self._write(self.params, np.array([p.words(self.softcap) for p in params], np.uint32))

    def set_positions(self, positions):
        """The position each row's next step consumes (the drawn token's index is one more); -1: idle row."""
        p = np.full((self.rows, 4), -1, np.int32)
        p[:, 0] = positions
        self._write(self.positions, p)

    def program(self, logits: int, tokens: int | None = None):
        """logits: L1 address of the logits on every logits core; tokens: of the first row's token, another place than `tokens` -> the mesh program."""
        tokens = self.tokens.buffer_address() if tokens is None else tokens
        xy = lambda c: (lambda v: [v.x, v.y])(self.mesh.worker_core_from_logical_core(ttnn.CoreCoord(*c)))  # noqa: E731
        chips = self.mesh.get_num_devices()
        node = lambda i: self.mesh.get_fabric_node_id(ttnn.MeshCoordinate(0, i % chips))  # noqa: E731
        kernel = lambda name, cores, args, config: ttnn.KernelDescriptor(  # noqa: E731
            kernel_source=str(KERNELS / name), source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=self._grid(cores), compile_time_args=[], runtime_args=args, config=config, defines=places,
        )  # fmt: skip
        scan, owner, hub = (t.buffer_address() for t in (self.scan_mem, self.owner_mem, self.hub_mem))
        scan_data, owner_data, hub_data = (t.buffer_address() for t in self.data)
        places = [("SCAN_DATA", f"{scan_data}u"), ("OWNER_DATA", f"{owner_data}u"), ("HUB_DATA", f"{hub_data}u"), ("TILE_BYTES", f"{self.stride}u")]
        owner_values = owner_data + len(self.cores) * MAXIMA
        owner_lists = owner_values + 128 * MAX_TOP_K + LIST
        mesh_program = ttnn.MeshProgramDescriptor()
        for c in range(chips):
            valid = [max(0, min(t, (self.vocab - c * self.vocab_chip - f) // 32)) for t, f in zip(self.tiles, self.first_id)]
            used = [i for i, v in enumerate(valid) if v]
            scan_args = [ttnn.RuntimeArgs() for _ in range(3)]
            for place, i in enumerate(used):
                x, y = self.cores[i]
                args = [scan, logits, valid[i], self.rows, self.face]
                for rt in scan_args[1:]:
                    rt[x][y] = args
                scan_args[0][x][y] = [*args, owner_data + place * MAXIMA, owner, *sum((xy(o) for o in self.owners), [])]
            sources = sum((xy(self.cores[i]) + [valid[i], c * self.vocab_chip + self.first_id[i]] for i in used), [])
            owner_args, order = ttnn.RuntimeArgs(), self._shard_order(self.owners)
            assert sorted(order) == list(range(self.rows))
            for r, (x, y) in enumerate(self.owners):
                owner_args[x][y] = [
                    owner, r, logits, self.face, self.params.buffer_address(), self.positions.buffer_address(),
                    *xy(self.hub), hub, hub_data + (c * self.rows + r) * LIST, 4 * self.rows * LIST,
                    tokens + 4 * r, len(used), owner_values, *sources,
                ]  # fmt: skip
            helper_args = [ttnn.RuntimeArgs() for _ in range(2)]
            for rt in helper_args:
                for x, y in self.owners:
                    rt[x][y] = [owner, self.params.buffer_address(), owner_lists]
            hub_args = ttnn.RuntimeArgs()
            hx, hy = self.hub
            hub_args[hx][hy] = [
                hub, self.rows, c, *xy(self.hub), owner_lists, owner, *sum((xy(o) for o in self.owners), [])
            ]  # fmt: skip
            on = [self.cores[i] for i in used]
            prog = ttnn.ProgramDescriptor(
                kernels=[
                    kernel("scan.cpp", on, scan_args[0], ttnn.WriterConfigDescriptor()),
                    kernel("scan.cpp", on, scan_args[1], ttnn.ReaderConfigDescriptor()),
                    kernel("scan.cpp", on, scan_args[2], ttnn.ComputeConfigDescriptor()),
                    kernel("owner.cpp", self.owners, owner_args, ttnn.WriterConfigDescriptor()),
                    kernel("helper.cpp", self.owners, helper_args[0], ttnn.ReaderConfigDescriptor()),
                    kernel("helper.cpp", self.owners, helper_args[1], ttnn.ComputeConfigDescriptor()),
                    kernel("hub.cpp", [self.hub], hub_args, ttnn.WriterConfigDescriptor()),
                ],
                semaphores=[],
                cbs=[],
            )
            for peer in (c + 1, c + chips - 1):
                fab = ttnn.setup_fabric_connection(self.mesh, node(c), node(peer), 0, prog, ttnn.CoreCoord(*self.hub))
                prog.kernels[-1].runtime_args[hx][hy].extend(fab)
            m = ttnn.MeshCoordinate(0, c)
            mesh_program[ttnn.MeshCoordinateRange(m, m)] = prog
        return mesh_program

    def run(self, program):
        """Queue one step (traceable) -> the tokens tensor: replicated uint32 [1, 1, 1, 16], a word per row."""
        ttnn.generic_op([self.params, self.tokens], program)
        return self.tokens


class Pair:
    """32 rows in tiles of 32: two samplers of 16, one after the other, over the same data buffers. The second one's logits start behind the
    tiles' first two faces, its tokens behind the first one's."""

    def __init__(self, share: Sampler, **kw):
        self.halves = [Sampler(share.mesh, share=share, face_rows=16, tile_rows=32, places=32 >> i, **kw) for i in range(2)]
        self.tokens = self.halves[0].tokens

    def set_params(self, params):
        for i, h in enumerate(self.halves):
            h.set_params(params[16 * i : 16 * i + 16])

    def set_positions(self, positions):
        for i, h in enumerate(self.halves):
            h.set_positions(positions[16 * i : 16 * i + 16])

    def program(self, logits: int):
        return [h.program(logits + 2048 * i, self.tokens.buffer_address() + 64 * i) for i, h in enumerate(self.halves)]

    def run(self, programs):
        for h, p in zip(self.halves, programs):
            ttnn.generic_op([h.params, self.tokens], p)
        return self.tokens
