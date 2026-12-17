# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""K-E phase 3: WHERE a draft rank's tensors live, so ONE ``DraftFused`` constructor serves the three arrangements.

* ``Single(dev)``        one rank on one device (G-E1 / G-E2: the rank program on a chip of its own, or the ranks of ``LockstepDrafter`` on one device, each its own object).
* ``ViewRank(dev, r)``   the SPMD rank program of a ``Mesh`` as seen from device ``r``: every ``PerRank`` tensor uploads rank r's part only. ``tp`` such objects on ONE device in lockstep ARE the mesh drafter
                         (``MeshDrafter`` with ``ranks`` = the views): the ttsim stand-in of the 1 x tp mesh (one chip, no CCL: ``reduce`` is a sum), exact by construction.
* ``Mesh(mesh)``         ONE rank object whose tensors are mesh tensors: replicated (equal on every chip: activations, norms, tables, the embedding) or per device (``PerRank``: the rank's weight shards, codebook
                         shard, lm_head shard) through ``mesh_slices.PerDevice`` (``from_host_shards``, the WP4 helper the target model uses). Every ttnn op is then SPMD: one launch computes all tp ranks.

``PerRank`` = the tensors of the ranks (index = device) passing through the handful of torch ops the constructors of ``DraftTT`` / ``DraftFused`` apply to a weight (slice, ``.t()``, ``reshape``, ``permute``, ``unsqueeze``,
``contiguous``, ``to``); ``cat`` concatenates parts of either kind. ``stack_ranks`` turns the tp ``RankShard`` of ``weights.shard_weights`` into one ``RankShard`` whose per-rank fields are ``PerRank`` (a field equal on
every rank stays one plain tensor: replicated)."""

from __future__ import annotations

import dataclasses
import os

import torch

import ttnn

DRAM = ttnn.DRAM_MEMORY_CONFIG


class PerRank:
    """The per-rank values of one tensor (``parts[r]`` = rank r's); torch ops apply to every part."""

    def __init__(self, parts):
        self.parts = list(parts)

    def _map(self, f):
        return PerRank([f(p) for p in self.parts])

    def __getitem__(self, i):
        return self._map(lambda p: p[i])

    def t(self):
        return self._map(lambda p: p.t())

    def contiguous(self):
        return self._map(lambda p: p.contiguous())

    def reshape(self, *shape):
        return self._map(lambda p: p.reshape(*shape))

    def permute(self, *dims):
        return self._map(lambda p: p.permute(*dims))

    def unsqueeze(self, d):
        return self._map(lambda p: p.unsqueeze(d))

    def to(self, dtype):
        return self._map(lambda p: p.to(dtype))

    def clone(self):
        return self._map(lambda p: p.clone())

    def dim(self):
        return self.parts[0].dim()

    @property
    def dtype(self):
        return self.parts[0].dtype

    @property
    def shape(self):
        return self.parts[0].shape

    def __len__(self):
        return len(self.parts)


def cat(items, dim=0):
    """``torch.cat`` of plain tensors and / or ``PerRank`` (a plain one repeats on every rank)."""
    per = [x for x in items if isinstance(x, PerRank)]
    if not per:
        return torch.cat(list(items), dim)
    n = len(per[0])
    return PerRank([torch.cat([x.parts[r] if isinstance(x, PerRank) else x for x in items], dim) for r in range(n)])


def stack_ranks(shards):
    """tp ``weights.RankShard`` -> one ``RankShard`` for the SPMD rank program: a tensor that differs between the ranks is a ``PerRank``, one that is equal on all of them stays the rank-0 tensor (replicated).
    ``.shards`` keeps every rank's ``Shard`` (``ViewRank`` reads its own; the SPMD rank object reports rank 0's)."""

    def merge(vals):
        v0 = vals[0]
        return v0 if all(v is v0 or torch.equal(v, v0) for v in vals[1:]) else PerRank(vals)

    def pick(objs):
        out = {}
        for f in dataclasses.fields(objs[0]):
            vals = [getattr(o, f.name) for o in objs]
            if f.name == "shard":
                out[f.name] = vals[0]
            elif f.name == "layers":
                out[f.name] = [pick(ls) for ls in zip(*vals)]
            else:
                out[f.name] = merge(vals)
        return type(objs[0])(**out)

    st = pick(list(shards))
    st.shards = [s.shard for s in shards]
    return st


class Single:
    """One rank, one device (the default)."""

    view = None
    n = 1

    def __init__(self, dev):
        self.dev = dev

    def part(self, x):
        if isinstance(x, PerRank):
            raise ValueError("a PerRank tensor needs a ViewRank / Mesh placement")
        return x

    def put(self, x, dtype, layout):
        return ttnn.from_torch(self.part(x), dtype=dtype, layout=layout, device=self.dev, memory_config=DRAM)

    def read(self, t):
        return ttnn.to_torch(t)

    def read_async(self, t):
        """D-749 R4: (host tensor, event): the D2H of this rank's copy of ``t`` ENQUEUED behind the launches already on the queue (non-blocking) + one event; ``read_finish`` waits for the event only."""
        return ttnn.from_device(t, blocking=False), ttnn.record_event(self.dev, 0)

    def read_finish(self, pending):
        host, event = pending
        ttnn.event_synchronize(event)
        return ttnn.to_torch(host)

    def feed(self, dev_tensor, parts, dtype, layout):
        """Rewrite a persistent tensor in place from the per-rank host values ``parts`` (this rank's part): the per-round gather indices of the codebook lookups."""
        h = ttnn.from_torch(parts[self.view or 0], dtype=dtype, layout=layout)
        ttnn.copy_host_to_device_tensor(h, dev_tensor)

    def refill(self, dev_tensor, x, dtype, layout):
        """Rewrite a persistent tensor in place from torch ``x`` (this rank's part of a ``PerRank``): the same bytes ``put`` would upload, at the SAME address (a captured trace keeps its addresses)."""
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(self.part(x), dtype=dtype, layout=layout), dev_tensor)


class ViewRank(Single):
    """Rank ``r`` of a ``PerRank`` weight set on its own: ``put`` uploads part r."""

    def __init__(self, dev, r: int):
        super().__init__(dev)
        self.view = int(r)

    def part(self, x):
        return x.parts[self.view] if isinstance(x, PerRank) else x


class Mesh(Single):
    """The SPMD rank program on a 1 x tp mesh: mesh tensors."""

    def __init__(self, mesh):
        super().__init__(mesh)
        self.n = int(mesh.get_num_devices())
        self._pd = None

    @property
    def per_device(self):
        if self._pd is None:
            from models.demos.blackhole.qwen4_35b_a3b.ttnn.mesh_slices import PerDevice

            self._pd = PerDevice(self.dev)
        return self._pd

    def put(self, x, dtype, layout):
        if isinstance(x, PerRank):
            if len(x) != self.n:
                raise ValueError(f"{len(x)} per-rank tensors for a mesh of {self.n} devices")
            return self.per_device.upload(x.parts, dtype, layout, DRAM)
        return ttnn.from_torch(x, dtype=dtype, layout=layout, device=self.dev, memory_config=DRAM)

    def refill(self, dev_tensor, x, dtype, layout):
        if isinstance(x, PerRank):
            if len(x) != self.n:
                raise ValueError(f"{len(x)} per-rank tensors for a mesh of {self.n} devices")
            return self.feed(dev_tensor, x.parts, dtype, layout)
        super().refill(dev_tensor, x, dtype, layout)

    def feed(self, dev_tensor, parts, dtype, layout):
        """Rewrite a persistent per-device tensor in place: ``parts[d]`` = the bytes of device d (the per-round gather indices of the codebook lookups)."""
        pd = self.per_device
        pd.feed(pd.hosts(list(parts), dtype, layout), dev_tensor)

    def read(self, t):
        return ttnn.to_torch(ttnn.get_device_tensors(t)[0])

    def read_async(self, t):
        """``Single.read_async`` for a mesh tensor: device 0's copy only (the replicated words: 128 B), one event on the mesh."""
        return ttnn.from_device(ttnn.get_device_tensors(t)[0], blocking=False), ttnn.record_event(self.dev, 0)

    def read_ranks(self, t, dim):
        """Every device's copy of ``t`` concatenated on ``dim`` (the host merge of the selector reads the top-16 of all ranks). Default: one blocking read + conversion per device (4 x 2 tensors per round; the measured G-E4 path).
        D-738 (2a) ``QWEN4_DRAFT_READ=mesh`` (OPT-IN, not yet run on silicon): ONE mesh read through the composer (the 4 shards' reads are issued together and finished once, then one host conversion): ~0.65 ms of the 3.45 ms
        ``read_ms`` of G-E4 [E, modelled]."""
        if os.environ.get("QWEN4_DRAFT_READ", "each") != "mesh":
            return torch.cat([ttnn.to_torch(d) for d in ttnn.get_device_tensors(t)], dim)
        host = ttnn.to_torch(
            t, mesh_composer=ttnn.ConcatMeshToTensor(self.dev, dim=0)
        )  # the repo's composer pattern (kv_pool, model_build): dim 0, then the device axis is split off
        return torch.cat(list(host.reshape(self.n, *t.shape).unbind(0)), dim)
