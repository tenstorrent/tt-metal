# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""B5-RINGLITE host tests of ``ttnn/mesh_slices.py`` (record / replay of per-slice uploads) with a fake mesh: no device.
Run: env -u TT_VISIBLE_DEVICES python -m pytest --noconftest models/demos/blackhole/qwen4_35b_a3b/tests/test_mesh_slices_no_device.py
"""

from types import SimpleNamespace

import pytest
import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.ttnn import mesh_slices as ms_mod
from models.demos.blackhole.qwen4_35b_a3b.ttnn.model import BuildContext, LayerSpec, ModelOptions


class FakeMesh:
    shape = (1, 2)

    def get_num_devices(self):
        return 2


class FakeDev:
    def __init__(self, src):
        self.src, self.topology = src, None

    def update_tensor_topology(self, topo):
        self.topology = topo


class FakeHost:
    def __init__(self, data, dtype="bf16", layout="tile"):
        self.data, self.dtype, self.layout = data, dtype, layout
        self.shape = tuple(data.shape)


@pytest.fixture
def fake(monkeypatch):
    log = SimpleNamespace(uploads=[], host_conversions=0)

    def from_torch(t, dtype=None, **kw):  # host conversion (device given: the original replicates; not exercised here)
        log.host_conversions += 1
        return FakeHost(t, str(dtype), str(kw.get("layout")))

    def to_device(t, device=None, **kw):
        log.uploads.append(t)
        return FakeDev(t)

    def from_host_shards(shards, shape):
        return SimpleNamespace(shards=list(shards), shape=shape)

    monkeypatch.setattr(ttnn, "from_torch", from_torch)
    monkeypatch.setattr(ttnn, "to_device", to_device)
    monkeypatch.setattr(ttnn, "from_host_shards", from_host_shards)
    monkeypatch.setattr(ttnn, "is_tensor_storage_on_device", lambda t: isinstance(t, FakeDev))
    monkeypatch.setattr(ttnn, "synchronize_device", lambda m: None)
    return log


def _ms(mesh=None):
    m = ms_mod.MeshSlices(mesh or FakeMesh(), (0, 1), topology="TOPO")
    m._o_from_torch, m._o_to_device = ttnn.from_torch, ttnn.to_device
    return m


def _unit_factory(mesh):
    """A fake layer: three uploads whose data depend on the chip."""

    def make(spec):
        chip = spec.build.chip
        a = ttnn.from_torch(torch.full((2, 2), float(chip)), ttnn.bfloat16, device=mesh, layout="tile")
        b = ttnn.from_torch(
            torch.full((2, 4), 10.0 + chip),
            ttnn.bfloat16,
            device=mesh,
            layout="rm",
            mesh_mapper=ttnn.ReplicateTensorToMeshWrapper(None),
        )
        c = ttnn.to_device(FakeHost(torch.full((4, 4), 100.0 + chip)), mesh)
        return SimpleNamespace(chip=chip, tensors=(a, b, c))

    return make


def _spec(mesh):
    return LayerSpec(0, "linear_attention", BuildContext(mesh, SimpleNamespace(), None, 0, ModelOptions()))


def test_replay_gives_each_device_its_slice(fake):
    mesh = FakeMesh()
    m = _ms(mesh)
    m.mode = None
    ttnn.from_torch, ttnn.to_device = m._from_torch, m._to_device
    try:
        layer = m.built_unit(_unit_factory(mesh), _spec(mesh), ms_mod._build_for)
    finally:
        ttnn.from_torch, ttnn.to_device = m._o_from_torch, m._o_to_device
    assert layer.chip == 0
    # the REAL build's three uploads carry (slice 0, slice 1) shards; the collect pass of slice 1 uploaded replicated single hosts
    real = [u for u in fake.uploads if hasattr(u, "shards")]
    assert len(real) == 3
    vals = [[float(s.data.flatten()[0]) for s in u.shards] for u in real]
    assert vals == [[0.0, 1.0], [10.0, 11.0], [100.0, 101.0]]
    assert all(t.topology == "TOPO" for t in layer.tensors)
    assert not m.rec  # host copies dropped after the build


def test_sequence_mismatch_raises(fake):
    mesh = FakeMesh()
    m = _ms(mesh)
    ttnn.from_torch, ttnn.to_device = m._from_torch, m._to_device
    try:

        def make(spec):  # slice 1 builds a different shape than slice 0
            n = 2 if spec.build.chip == 0 else 3
            return ttnn.from_torch(torch.zeros(n, n), ttnn.bfloat16, device=mesh, layout="tile")

        with pytest.raises(ms_mod.UploadMismatch):  # allow-pytest.raises: run with --noconftest
            m.built_unit(make, _spec(mesh), ms_mod._build_for)
        with pytest.raises(ms_mod.UploadMismatch):  # allow-pytest.raises: slice 1 builds fewer uploads
            m.built_unit(
                lambda s: [ttnn.from_torch(torch.zeros(2, 2), ttnn.bfloat16, device=mesh, layout="tile") for _ in range(2 - s.build.chip)],
                _spec(mesh), ms_mod._build_for,
            )  # fmt: skip
    finally:
        ttnn.from_torch, ttnn.to_device = m._o_from_torch, m._o_to_device


def test_other_mappers_and_host_calls_pass_through(fake):
    mesh = FakeMesh()
    m = _ms(mesh)
    ttnn.from_torch, ttnn.to_device = m._from_torch, m._to_device
    try:
        with m.build():  # a shard mapper, no device, and an already-on-device tensor are not uploads of a slice
            ttnn.from_torch(torch.zeros(2, 2), ttnn.bfloat16, device=mesh, mesh_mapper=object())
            ttnn.from_torch(torch.zeros(2, 2), ttnn.bfloat16, layout="tile")
            ttnn.to_device(FakeDev(1), mesh)
            assert m.pos == 0
    finally:
        ttnn.from_torch, ttnn.to_device = m._o_from_torch, m._o_to_device
    assert m.stats["uploads"] == 0 and m.stats["passthrough"] == 3


def test_chip_count_must_match_the_mesh():
    with pytest.raises(ValueError):  # allow-pytest.raises: run with --noconftest
        ms_mod.MeshSlices(FakeMesh(), (0, 1, 2), topology="T")


# ---- WP4: PerDevice (different bytes per device for data built after the layers) ---------------------------------------------------------------
def test_per_device_upload_and_feed_keep_device_order(fake, monkeypatch):
    fed = []
    monkeypatch.setattr(ttnn, "copy_host_to_device_tensor", lambda host, dev: fed.append((host, dev)), raising=False)
    pd = ms_mod.PerDevice(FakeMesh())
    pd._topology = "TOPO"
    a, b = torch.zeros(2, 2), torch.ones(2, 2)
    dev = pd.upload([a, b], ttnn.bfloat16, "tile", "DRAM")
    assert all(h.data is x for h, x in zip(fake.uploads[0].shards, (a, b))) and dev.topology == "TOPO"
    # an equal torch object (devices of one pair) is converted once
    before = fake.host_conversions
    hosts = pd.hosts([a, a], ttnn.bfloat16, "tile")
    assert fake.host_conversions == before + 1 and hosts[0] is hosts[1]
    pd.feed(pd.hosts([a, b], ttnn.bfloat16, "tile"), dev)
    assert fed[0][1] is dev and all(h.data is x for h, x in zip(fed[0][0].shards, (a, b)))
    with pytest.raises(ValueError):  # allow-pytest.raises: run with --noconftest
        pd.hosts([a], ttnn.bfloat16, "tile")  # one tensor per device
