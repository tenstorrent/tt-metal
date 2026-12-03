# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""pytest plugin (pone perf-trace Blocker 1): KERN_IND_ROUTE=snapshot,window,engram routes the fabric ops' direct entry
points through their INDIRECT paths (SnapshotSend._call_dyn -> call_ind, WindowSend.fused -> fused_ind,
EngramLookup.__call__ -> ind): each call writes its own values into a chunk scalar table (words 0..; registered with
tt/indirect.set_table) and calls the indirect path with Ind(word) values. Run the ORIGINAL device tests with it, so all
their checks apply to the indirect kernels:

    pytest -p models.demos.deepseek_v41_flash_d_p.tests.indirect_route \\
        models/demos/deepseek_v41_flash_d_p/tests/test_snapshot_send.py ...     (env KERN_IND_ROUTE=snapshot)

At the end it prints KERN_IND_ROUTE_CALLS {op: indirect calls} (a test that never reached the op shows 0)."""

import os

WORDS = 64
CALLS: dict = {}


class _Table:
    def __init__(self):
        self._by = {}

    def write(self, mesh, words) -> None:
        import torch

        import ttnn
        from models.demos.deepseek_v41_flash_d_p.tt import indirect as IND

        w = [int(x) & 0xFFFFFFFF for x in words] + [0] * (WORDS - len(words))
        host = ttnn.from_torch(
            torch.tensor([w], dtype=torch.int64).to(torch.uint32),
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )
        t = self._by.get(id(mesh))
        if t is None or t[0] is not mesh:
            dev = ttnn.to_device(host, mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            self._by[id(mesh)] = (mesh, dev)
            IND.set_table(mesh, dev)
        else:
            ttnn.copy_host_to_device_tensor(host, t[1])


_T = _Table()


def _route(op):
    from models.demos.deepseek_v41_flash_d_p.tt import indirect as IND

    if op == "snapshot":
        from models.demos.deepseek_v41_flash_d_p.tt import snapshot_send as M

        def _call_dyn(self, ring, slab, page0, blocks):
            rrp, cp = self.packed(blocks)
            _T.write(self.mesh, [int(page0), rrp, cp])
            self.call_ind(ring, slab, IND.Ind(0), IND.Ind(1), IND.Ind(2))
            CALLS[op] = CALLS.get(op, 0) + 1

        M.SnapshotSend._call_dyn = _call_dyn
    elif op == "window":
        from models.demos.deepseek_v41_flash_d_p.tt import window_send as M

        def fused(self, region, tail, rows, ring, pieces):
            vals = []
            for src, dst, n in pieces:
                vals += [int(src), int(dst), int(n)]
            vals += [0] * (3 * M.RING_PIECES - len(vals))
            _T.write(self.mesh, vals)
            words = [IND.Ind(j) for j in range(3 * M.RING_PIECES)]
            self.fused_ind(region, tail, rows, ring, [tuple(words[3 * p : 3 * p + 3]) for p in range(M.RING_PIECES)])
            CALLS[op] = CALLS.get(op, 0) + 1

        M.WindowSend.fused = fused
    elif op == "engram":
        from models.demos.deepseek_v41_flash_d_p.tt import engram_device as M

        def call(self, ids_in, hist, start, valid, tail=None):
            _T.write(self.mesh, [int(start), int(valid)])
            CALLS[op] = CALLS.get(op, 0) + 1
            return self.ind(ids_in, hist, IND.Ind(0), IND.Ind(1), tail=tail)

        M.EngramLookup.__call__ = call
    else:
        raise ValueError(f"KERN_IND_ROUTE: unknown op {op!r}")


def pytest_configure(config):
    for op in [o for o in os.environ.get("KERN_IND_ROUTE", "").split(",") if o]:
        _route(op)
        CALLS.setdefault(op, 0)


def pytest_unconfigure(config):
    if CALLS:
        print(f"KERN_IND_ROUTE_CALLS {CALLS}", flush=True)
