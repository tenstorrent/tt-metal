# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""B5-RINGLITE: run the per-chip SLICE model on a real multi-device mesh (device d holds slice ``chips[d]`` of the converter files).

The layer / parts classes (b4-layer0, b2-*) were written for a 1x1 mesh: every upload is ``ttnn.from_torch(..., device=mesh)`` or
``ttnn.to_device(host, mesh)`` of ONE chip's data, replicated by ttnn to every device of the mesh. Instead of threading a "chip list" through ~120
upload sites, the upload is REPLAYED once per slice (``MeshSlices``):

    for k in 1 .. K-1:   collect(k):  build the unit with chip = chips[k]; every upload (host form) is recorded (and really executed, replicated,
                                      then freed with the throw-away unit)
    build():                          build the unit with chip = chips[0]; upload j = ``from_host_shards([host_0, host_1 .. host_K-1])`` -> to_device
                                      = device d gets slice d's bytes of upload j.  The call sequences of the K builds must match (shape / dtype /
                                      layout / memory config per call: ``UploadMismatch`` otherwise).

Uploads that are not plain replicated ones (a mapper other than ``ReplicateTensorToMesh`` / none, e.g. ``gdn_step.constant_tiles`` which already
stacks per-device values) pass through unchanged: they are derived from the (now per-device) tensors, so they come out right.

Programs that carry a chip-dependent COMPILE arg need one program per device: only ``experts_tail`` (``local_lo``); ``install`` sets
``experts_tail.PER_DEVICE_LOCAL_LO``.  QSA ``row0`` = 16 * (slice // 2) is identical for slices {0, 1} (both of pair 0): a pair mesh needs nothing; a mesh holding slices of both pairs
(1x4) runs the row0 = 0 chain on row-permuted blocks (``layer.QSA_CANONICAL_ROWS``, ``QsaShard``).

For the 1x4 ring: ``chips = (0, 1, 2, 3)``, mesh shape (1, 4), ``ModelOptions.ring_devices = 4`` and the per-device QSA step inputs.
"""

from __future__ import annotations

import contextlib
import dataclasses
import gc
from typing import Callable, Sequence

import torch

import ttnn

ACTIVE = None  # the installed ``MeshSlices`` (set by ``install``, cleared by ``uninstall``): objects SHARED by every pass of ``built_unit`` (QWEN4_PAGED_IDX's ``PagedIdx``) ask it which pass is running


def current_pass():
    """``("collect", k)`` during the throw-away collect pass of slice k, ``("build",)`` during the real build, None when no replay is installed / between passes.  A shared per-build object (registry, memo) may
    be mutated only by the real pass, but its device uploads must be the same call for call in every pass (``UploadMismatch``).
    """
    ms = ACTIVE
    if ms is None or ms.mode is None:
        return None
    return ("collect", ms.k) if ms.mode == "collect" else ("build",)


def layer_impl():
    """The module whose ``FileExperts`` builds the experts (ttnn/layer.py, via the model factory's loader)."""
    from models.demos.blackhole.qwen4_35b_a3b.ttnn import gdn_p3, model_build

    gdn_p3.configure()  # the layer module imports gdn_step: the p3 preset has to be selected first (same as default_layer_factory)

    return model_build.layer_impl()


class UploadMismatch(RuntimeError):
    pass


def _sig(host, mc) -> tuple:
    return (tuple(host.shape), str(host.dtype), str(host.layout), repr(mc))


class MeshSlices:
    """Record / replay of the host -> device uploads of per-slice builds on one mesh (see the module docstring)."""

    def __init__(self, mesh, chips: Sequence[int], topology=None):
        self.mesh, self.chips = mesh, tuple(int(c) for c in chips)
        if len(self.chips) != int(mesh.get_num_devices()):
            raise ValueError(f"{len(self.chips)} slices for a mesh of {mesh.get_num_devices()} devices")
        self.mode: str | None = None
        self.k = 0
        self.pos = 0
        self.rec: dict[int, list] = {}
        self.stats = dict(uploads=0, passthrough=0)
        self._o_from_torch = self._o_to_device = None
        # the topology label a replicated upload carries (so the sharded uploads are indistinguishable for the stamping helpers)
        if topology is None:
            probe = ttnn.from_torch(
                torch.zeros(1, 1, 32, 32), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh,
                mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
            )  # fmt: skip
            topology = probe.tensor_topology()
            del probe
        self.topology = topology

    # ---- patching ---------------------------------------------------------------------------------------------------------
    def install(self):
        from models.demos.blackhole.qwen4_35b_a3b.config import Qwen4Config  # noqa: F401  (import check only)
        from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import experts_stock as es
        from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import experts_tail as et
        from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import gr_read, qsa_gr_read
        from models.demos.blackhole.qwen4_35b_a3b.ttnn.hcdense_consts import CFG

        global ACTIVE
        self._o_from_torch, self._o_to_device = ttnn.from_torch, ttnn.to_device
        ttnn.from_torch, ttnn.to_device = self._from_torch, self._to_device
        ACTIVE = self
        if len(self.chips) > 1:
            los = [es.Geo.from_config(CFG, ep=4, chip=c).local_lo for c in self.chips]
            et.PER_DEVICE_LOCAL_LO = los
            n = len(self.chips)

            def expert_mapping(
                geo,
            ):  # [N, E] int32: page r (read by device r) holds the owner coordinate of this device's experts
                m = torch.full((n, geo.global_experts), 255, dtype=torch.int32)
                m[:, geo.local_lo : geo.local_lo + geo.local_experts] = los.index(geo.local_lo)
                return m

            layer_impl().EXPERT_MAPPING = expert_mapping
            layer_impl().QSA_CANONICAL_ROWS = (
                len({c // 2 for c in self.chips}) > 1
            )  # QsaShard: row0 differs between the pairs
            # gr_read.noc_map reads its probe with a plain to_torch (no composer: fails on a mesh); qsa_gr_read.noc_map is the same probe with a
            # per-device read and a cross-device equality check: the maps are identical (S1b), reuse it.
            gr_read._NOC_MAPS[id(self.mesh)] = qsa_gr_read.noc_map(self.mesh)
        return self

    def uninstall(self):
        """Restore ttnn.from_torch / to_device. The per-device experts_tail programs stay (they are built at CALL time): ``reset_programs``."""
        global ACTIVE
        if self._o_from_torch is not None:
            ttnn.from_torch, ttnn.to_device = self._o_from_torch, self._o_to_device
            self._o_from_torch = self._o_to_device = None
        if ACTIVE is self:
            ACTIVE = None

    @staticmethod
    def reset_programs():
        from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import experts_tail as et

        et.PER_DEVICE_LOCAL_LO = None
        layer_impl().EXPERT_MAPPING = None
        layer_impl().QSA_CANONICAL_ROWS = False

    def __enter__(self):
        return self.install()

    def __exit__(self, *exc):
        self.uninstall()
        self.reset_programs()

    # ---- the two patched entry points ---------------------------------------------------------------------------------------
    @staticmethod
    def _replicated(mapper) -> bool:
        return mapper is None or isinstance(mapper, ttnn.ReplicateTensorToMeshWrapper)

    def _from_torch(self, tensor, dtype=None, **kw):
        if (
            self.mode is None
            or kw.get("device") is not self.mesh
            or not self._replicated(kw.get("mesh_mapper"))
            or tensor is None
            or kw.get("spec") is not None
        ):
            self.stats["passthrough"] += 1
            return self._o_from_torch(tensor, dtype, **kw)
        mc = kw.get("memory_config")
        host_kw = {k: v for k, v in kw.items() if k not in ("device", "mesh_mapper", "cq_id")}
        host = self._o_from_torch(tensor, dtype, **host_kw)
        return self._upload(host, mc)

    def _to_device(self, tensor, device=None, **kw):
        if self.mode is None or device is not self.mesh or ttnn.is_tensor_storage_on_device(tensor):
            self.stats["passthrough"] += 1
            return self._o_to_device(tensor, device, **kw)
        return self._upload(tensor, kw.get("memory_config"))

    def _upload(self, host, mc):
        sig = _sig(host, mc)
        kw = {} if mc is None else dict(memory_config=mc)
        self.stats["uploads"] += 1
        if self.mode == "collect":
            self.rec[self.k].append((sig, host))
            return self._o_to_device(
                host, self.mesh, **kw
            )  # replicated, real: the throw-away unit keeps building on it
        shards = [host]
        for k in range(1, len(self.chips)):
            if self.pos >= len(self.rec[k]):
                raise UploadMismatch(
                    f"upload #{self.pos}: slice {self.chips[k]}'s build made only {len(self.rec[k])} uploads"
                )
            sk, hk = self.rec[k][self.pos]
            if sk != sig:
                raise UploadMismatch(f"upload #{self.pos}: slice {self.chips[0]} {sig} != slice {self.chips[k]} {sk}")
            shards.append(hk)
        self.pos += 1
        dev = self._o_to_device(ttnn.from_host_shards(shards, self.mesh.shape), self.mesh, **kw)
        dev.update_tensor_topology(self.topology)
        return dev

    # ---- the passes ---------------------------------------------------------------------------------------------------------
    @contextlib.contextmanager
    def collect(self, k: int):
        assert self.mode is None and 1 <= k < len(self.chips)
        self.mode, self.k, self.rec[k] = "collect", k, []
        try:
            yield
        finally:
            self.mode = None

    @contextlib.contextmanager
    def build(self):
        assert self.mode is None
        self.mode, self.pos = "build", 0
        try:
            yield
            counts = {self.chips[k]: len(r) for k, r in self.rec.items()}
            if any(c != self.pos for c in counts.values()):
                raise UploadMismatch(f"slice {self.chips[0]} made {self.pos} uploads, the other slices {counts}")
        finally:
            self.mode = None
            self.rec.clear()

    def built_unit(self, base_factory: Callable, spec, make_build: Callable):
        """One unit (layer / parts) on the mesh: the collect passes of slices 1.. on throw-away builds, then the real build."""
        for k in range(1, len(self.chips)):
            with self.collect(k):
                tmp = base_factory(make_build(spec, self.chips[k]))
            del tmp
            gc.collect()
        ttnn.synchronize_device(self.mesh)
        with self.build():
            unit = base_factory(spec)
        gc.collect()
        return unit


class PerDevice:
    """WP4: host -> device with DIFFERENT bytes per device of the mesh, for data built AFTER the layers (the pair-dependent step inputs / permutations of the MTP round).
    ``upload`` makes a persistent device tensor, ``feed`` rewrites one in place (``copy_host_to_device_tensor`` of a host multi-device tensor).
    """

    def __init__(self, mesh):
        self.mesh = mesh
        self.n = int(mesh.get_num_devices())
        self._topology = None

    def _topo(self):
        if self._topology is None:  # the label a replicated upload carries (as ``MeshSlices.topology``)
            probe = ttnn.from_torch(
                torch.zeros(1, 1, 32, 32), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.mesh,
                mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh),
            )  # fmt: skip
            self._topology = probe.tensor_topology()
            del probe
        return self._topology

    def hosts(self, tensors, dtype, layout):
        """One host ttnn tensor per device from per-device torch tensors (an equal torch object is converted once)."""
        if len(tensors) != self.n:
            raise ValueError(f"{len(tensors)} per-device tensors for a mesh of {self.n}")
        made: dict[int, object] = {}
        for t in tensors:
            if id(t) not in made:
                made[id(t)] = ttnn.from_torch(t, dtype=dtype, layout=layout)
        return [made[id(t)] for t in tensors]

    def shards(self, hosts):
        return ttnn.from_host_shards(list(hosts), self.mesh.shape)

    def upload(self, tensors, dtype, layout, memory_config):
        dev = ttnn.to_device(self.shards(self.hosts(tensors, dtype, layout)), self.mesh, memory_config=memory_config)
        dev.update_tensor_topology(self._topo())
        return dev

    def feed(self, hosts, dev) -> None:
        ttnn.copy_host_to_device_tensor(self.shards(hosts), dev)


def _build_for(spec_or_build, chip: int):
    """A LayerSpec / BuildContext for ``chip`` with its own loader and shared dict (nothing of the throw-away build leaks into the real one)."""
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.model import BuildContext, LayerSpec
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.weights import WeightLoader

    def fresh(b: BuildContext) -> BuildContext:
        ld = None if b.loader is None else WeightLoader(b.mesh, b.cfg, b.weights_root, chip=chip)
        return dataclasses.replace(b, chip=chip, loader=ld, shared={})

    if isinstance(spec_or_build, LayerSpec):
        return dataclasses.replace(spec_or_build, build=fresh(spec_or_build.build))
    return fresh(spec_or_build)


def layer_factory(ms: MeshSlices, base_factory: Callable) -> Callable:
    """``Qwen4Model(layer_factory=...)``: every layer built on the mesh with per-device slice weights."""
    return lambda spec: ms.built_unit(base_factory, spec, _build_for)


def parts_factory(ms: MeshSlices, base_factory: Callable) -> Callable:
    """``Qwen4Model(parts_factory=...)``: embedding / final mixer / LM head / PLE / tail constants likewise."""
    return lambda build: ms.built_unit(base_factory, build, _build_for)


def draft_factory(ms: MeshSlices) -> Callable:
    """``MtpV2Model(draft_factory=...)`` (WP4): the MTP draft (its own decoder layer ``mtp0``, fc projections, terminal mixer) with per-device slice weights.  Called as
    ``f(build, parts)``; the collect passes build the draft of slice k on a throw-away copy of ``build`` (``parts`` is the real one: only its head weight / token-row
    allocator are used, and those uploads replay identically)."""
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.mtp import MtpDraft

    return lambda build, parts: ms.built_unit(lambda b: MtpDraft(b, parts), build, _build_for)


def ring_factories(ms: MeshSlices, draft: bool = False) -> dict:
    """The keyword arguments of ``Qwen4Model`` (``draft=True``: ``MtpV2Model``) that build every layer / part (/ draft) with per-device slice weights."""
    from models.demos.blackhole.qwen4_35b_a3b.ttnn import model_build as mbd

    kw = dict(
        layer_factory=layer_factory(ms, mbd.default_layer_factory),
        parts_factory=parts_factory(ms, mbd.default_parts_factory),
    )
    if draft:
        kw["draft_factory"] = draft_factory(ms)
    return kw
