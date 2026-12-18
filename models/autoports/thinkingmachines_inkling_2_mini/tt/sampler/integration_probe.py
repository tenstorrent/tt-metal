# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Exercise v1 reload and output handling offline with fixed TT logits."""

import argparse
from types import SimpleNamespace

import torch

import ttnn

from ..decoder.graph import Plan
from ..generator import Generator
from ..tail import LOCAL, VOCAB, Tail
from .integration import AsyncDecode
from .probe import reference


class Inputs:
    _copy = Plan._copy
    update = Plan.update
    update_pages = Plan.update_pages
    hybrid = False
    trace = True
    context = 2048
    chunk = False

    def __init__(self, mesh, rows, logits):
        self.rows = rows
        self.mesh = mesh
        self.table_shape = (rows, 16)

        def buffer(shape):
            return Tail.replicate(self, torch.zeros(shape, dtype=torch.int32), ttnn.int32)

        self.ids = buffer((1, 32))
        self.pos = buffer((1, 16))
        self.pages = buffer(self.table_shape)
        self.tables = [self.pages]
        self.update(torch.tensor([17]), torch.tensor([0]), torch.zeros(1, 1, dtype=torch.int32))
        split = logits.repeat(rows, 1).view(rows, 4, LOCAL).transpose(0, 1).reshape(-1, LOCAL)
        host = ttnn.from_torch(
            split, layout=ttnn.ROW_MAJOR_LAYOUT, dtype=ttnn.float32, mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0)
        )
        self.logits = ttnn.to_device(host, mesh)

    def execute(self):
        # The backbone is excluded. Keep its output fixed through all draws.
        return self.logits

    eager = execute


class Fixture:
    hybrid = False
    max_batch_size = 16
    context = 2048
    num_blocks = 32
    _check_pages = Generator._check_pages
    to_host = Tail.to_host

    def __init__(self, mesh, z, buckets):
        self.mesh = mesh
        self.model = SimpleNamespace(tail=self)
        self.buckets = {}
        self.decode_plans = {r: Inputs(mesh, r, z) for r in buckets}


def probe(mesh, buckets):
    z = torch.randn(4 * LOCAL, generator=torch.Generator().manual_seed(187))
    z[VOCAB:] = 999.0
    z[17] = z[LOCAL + 17] = 6.0
    g = Fixture(mesh, z, buckets)
    session = AsyncDecode(g)
    try:
        print("Capturing sampler traces against fixed logits", flush=True)
        session.warmup(trace=True)
        ids = torch.zeros(16, 1, dtype=torch.int32)
        pos = torch.full((16,), -1, dtype=torch.int32)
        pos[5] = 127
        table = torch.zeros(16, 16, dtype=torch.int32)
        seed = -(1 << 54) + 123
        params = SimpleNamespace(temperature=[1.0] * 16, top_k=[0] * 16, top_p=[1.0] * 16, seed=[seed] * 16)
        transition = dict(tokens=ids, start_pos=pos, page_table=table, enable_trace=True, read_from_device=False)
        request = dict(
            **transition,
            sampling_params=params,
            reload_inputs=True,
            reload_sampling_params=True,
            reset_sampling_state=True,
        )

        def submit(**kwargs):
            return session.read_decode_output(session.decode(**kwargs), async_read=True)

        def finish(result, device=True):
            output, events = result
            for event in events:
                ttnn.event_synchronize(event)
            return session.process_decode_output_host(output, is_tokens=device)

        first = submit(**request)
        table[5, 1] = 13
        # Neither token nor position is authoritative on a steady step.
        steady = dict(
            tokens=None,
            start_pos=None,
            enable_trace=True,
            sampling_params=params,
            read_from_device=False,
            reload_inputs=False,
        )
        second = submit(**steady, page_table=table, reload_page_table=True)
        third = submit(**steady, page_table=None)
        for step, item in enumerate((first, second, third)):
            out = finish(item)
            assert out.shape == (16, 1)
            assert out[5, 0] == reference(z, 127 + step, seed, 1.0, 0, 1.0)
            assert (out[torch.arange(16) != 5] == 0).all()

        def read(t):
            return ttnn.to_torch(t, mesh_composer=ttnn.ConcatMeshToTensor(mesh, dim=0))

        plan = g.decode_plans[1]
        assert (read(plan.pos)[:, 0] == 130).all()
        assert (read(plan.pages)[:, 1] == 13).all()
        print("Three delayed readbacks, token feedback and page-only refresh passed", flush=True)

        # The same request moves to slot 0 with two active companions.
        pos[5] = -1
        pos[0] = 130
        pos[2] = 5
        pos[15] = 7
        params.temperature[2] = 0.0
        remap = list(range(16))
        remap[0], remap[5] = 5, 0
        moved = finish(submit(**request, slot_remap=remap))
        assert moved[0, 0] == reference(z, 130, seed, 1.0, 0, 1.0)
        assert moved[2, 0] == 17
        assert moved[15, 0] == reference(z, 7, seed, 1.0, 0, 1.0)
        host = finish(submit(**transition), device=False)
        assert host.shape == (16, 1, VOCAB)
        assert torch.equal(host[[0, 2, 15], 0], z[:VOCAB].expand(3, -1))
        assert not host[1].any()
        print("Request movement and full-logit host transition passed", flush=True)

        params.top_k[0] = 64
        params.top_p[0] = 0.85
        filtered = finish(submit(**request))
        assert filtered[0, 0] == reference(z, 130, seed, 1.0, 64, 0.85)
        assert filtered[2, 0] == 17
        params.top_k[0] = 0
        params.top_p[0] = 1.0
        params.seed[0] = None
        finish(submit(**request))
        a = session.seeds[0]
        finish(submit(**request))
        assert session.seeds[0] != a
        assert session.steps == {"full": 6, "filtered": 1, "host": 1}
        print("Both sampler traces and commanded reseeding passed", session.steps, flush=True)
        if tuple(buckets) != (1, 16):
            params.seed = [seed] * 16
            params.temperature = [1.0] * 16
            params.top_p = [1.0] * 16
            for active in (2, 3, 4, 5, 8, 9, 16, 7, 1):
                expected = min(r for r in buckets if r >= active)
                pos.fill_(-1)
                pos[-active:] = 130
                for k in (0, 64):
                    params.top_k = [k] * 16
                    result = finish(submit(**request))
                    assert session.bucket == expected
                    target = reference(z, 130, seed, 1.0, k, 1.0)
                    assert (result[-active:] == target).all() and not result[:-active].any()
                    print(f"Checked {active=} bucket={expected} {k=}", flush=True)
    finally:
        session.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--buckets", type=int, nargs="+", default=[1, 16])
    args = parser.parse_args()
    torch.set_num_threads(4)
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
    mesh = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1, 4), l1_small_size=24576, trace_region_size=67108864)
    try:
        probe(mesh, args.buckets)
    finally:
        ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
