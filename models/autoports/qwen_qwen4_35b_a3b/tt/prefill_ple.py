# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Device n-gram tables for the prefill PLE lookup (tt/prefill.py Prefill.ple_emb_dev).

Interface: .slots (HPC mesh tensors, chip c slot j = head HPC c + j, row-major rows of 128 bf16), .local(h, rows) ->
row indices into head h's tensor, .table2d(j) -> slot j as a 2-D [rows, 128] tensor for ttnn.embedding.
  PleTableView: the decode stage's tt/mk/ple_stage.PleTable (served: one copy of the 41 GB table).
  CompactPleTable: tests; only the rows a prompt uses, gathered from the host NgramTable (no 10 GB/chip upload).
"""

from __future__ import annotations

import torch

import ttnn

DIM = 128


class _View:
    def table2d(self, j):
        if j not in self._t2:
            t = self.slots[j]
            self._t2[j] = ttnn.reshape(t, (t.shape[-2], t.shape[-1]))
        return self._t2[j]


class PleTableView(_View):
    def __init__(self, pt):
        self.slots, self.offsets, self._t2 = pt.slots, pt.offsets, {}
        # bfp8 table (tt/mk/ple_stage.py PleTable fmt "bfp8"): slots = codes, exps = block exponents
        self.bfp8, self.exps = getattr(pt, "bfp8", False), getattr(pt, "exps", [])

    def exps2d(self, j):
        k = ("e", j)
        if k not in self._t2:
            t = self.exps[j]
            self._t2[k] = ttnn.reshape(t, (t.shape[-2], t.shape[-1]))
        return self._t2[k]

    def local(self, h, rows):
        return rows.long() - int(self.offsets[h])


class CompactPleTable(_View):
    """rows_all [N, 16]: every n-gram row the test will look up (global indices, as model.ngram_ids)."""

    def __init__(self, mesh, host_table, rows_all, nchip=4):
        nh = rows_all.shape[-1]
        hpc = nh // nchip
        self.uniq = [torch.unique(rows_all[:, h].long()) for h in range(nh)]
        R = max(len(u) for u in self.uniq)
        self.slots, self._t2 = [], {}
        for j in range(hpc):
            t = torch.zeros(nchip, R, DIM, dtype=torch.bfloat16)
            for c in range(nchip):
                u = self.uniq[hpc * c + j]
                t[c, : len(u)] = host_table.lookup(u).to(torch.bfloat16)
            h_ = ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT,
                                 mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0))  # fmt: skip
            self.slots.append(ttnn.to_device(h_, mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG))

    def local(self, h, rows):
        u = self.uniq[h]
        i = torch.searchsorted(u, rows.long())
        assert bool((u[i.clamp(max=len(u) - 1)] == rows.long()).all()), "row not in the compact table"
        return i
