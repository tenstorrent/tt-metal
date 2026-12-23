# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""``Qwen38PlainLaneDecoder`` on shared page pools (the chain's own K/V and index pools) over a fake model, pagers and
importer (no device): the constructor, the layouts, the import without the KV admission, the pack off, the host import
runs on the fixed-size states."""

from types import SimpleNamespace

from models.demos.blackhole.qwen38_flash_next.tools import qwen38_batch_decode as batch
from models.demos.blackhole.qwen38_flash_next.tools.qwen38_batch_decode import Qwen38PlainLaneDecoder
from models.demos.blackhole.qwen38_flash_next.ttnn.qsa import Qwen38LanePaging

PAGING = Qwen38LanePaging(64, 20, 128)
POOLS = {0: "pools0", 1: "pools1"}
LANES = 4


class FakeModel:
    def __init__(self):
        self.calls = []

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)

        def call(*args, **kwargs):
            self.calls.append((name, args, kwargs))
            if name == "allocate_lane_state":
                return SimpleNamespace(name="ls")
            if name == "generic_lane_layout":
                return "gl"
            if name == "lane_layout":
                return "ll"
            if name == "resolve_lane_tokens":
                return SimpleNamespace(local_indices=None, local_values=None, packed=None, shard_row=None), None
            if name == "forward_decode_lanes":
                return SimpleNamespace(release_tensors=lambda: None, logits="logits")
            return None

        return call

    def named(self, name):
        return [c for c in self.calls if c[0] == name]


class Rig:
    def __init__(self, monkeypatch, shared=True, chain_paging=PAGING, **kwargs):
        self.events = []
        events = self.events
        monkeypatch.setattr(batch.ttnn, "synchronize_device", lambda mesh: None, raising=False)

        class Pager:
            def __init__(self, mesh, contract, layout, buffers=None):
                self.layout = layout

            def warm_moves(self, slot):
                pass

            def evict(self, lane, slot):
                events.append(("evict", lane))

            def rotate_ring_canonical(self, slot, length):
                events.append(("rotate", length))

            def readmit(self, slot, lane, position_row=None):
                events.append(("readmit", lane))

        class Pool:
            def __init__(self, mesh, layout, slots=1):
                self.slots = [SimpleNamespace(position=0)]

        class Importer:
            def __init__(self, pager, layout):
                self.layout = layout

            def import_lane(self, lane, length):
                events.append(("import", lane, length))

        monkeypatch.setattr(batch, "Qwen38TTNNLanePager", Pager)
        monkeypatch.setattr(batch, "Qwen38LaneHostPool", Pool)
        monkeypatch.setattr(batch, "Qwen38TTNNLaneImporter", Importer)
        self.model = FakeModel()
        self.chain = SimpleNamespace(
            mesh="mesh",
            state="state",
            built_target=SimpleNamespace(model=self.model),
            sampling=None,
            paging=chain_paging,
            pools=POOLS,
            write_page_table=lambda ids: events.append(("table", list(ids))) or True,
        )
        self.decoder = Qwen38PlainLaneDecoder(LANES, paging=PAGING, shared_pools=shared, **kwargs)


def test_the_constructor_needs_paging_for_shared_pools(expect_error):
    with expect_error(ValueError, "need paging"):
        Qwen38PlainLaneDecoder(LANES, shared_pools=True)
    assert Qwen38PlainLaneDecoder(LANES, paging=PAGING).shared_pools is False
    assert Qwen38PlainLaneDecoder(LANES).shared_pools is False


def test_prepare_passes_the_pools_and_excludes_kv_and_compressed(monkeypatch):
    rig = Rig(monkeypatch)
    assert rig.decoder.shared_pools is True
    assert rig.decoder.pools is None
    rig.decoder.prepare(rig.chain)
    assert rig.decoder.pools is POOLS
    ((_, args, kwargs),) = rig.model.named("allocate_lane_state")
    assert kwargs["paged"] is PAGING and kwargs["pools"] is POOLS
    ((_, gargs, gkwargs),) = rig.model.named("generic_lane_layout")
    assert gkwargs == {"exclude_kv": True, "exclude_compressed": True}
    assert rig.decoder.importer.layout == "gl"
    # the compile-warm pass still runs the (no-op) admission and the import on every lane
    assert [e for e in rig.events if e[0] == "import"] == [("import", lane, lane % 4) for lane in range(LANES)]
    assert rig.model.named("admit_lane_kv_paged")


def test_unshared_prepare_keeps_the_per_state_pools(monkeypatch):
    rig = Rig(monkeypatch, shared=False)
    rig.decoder.prepare(rig.chain)
    ((_, _, kwargs),) = rig.model.named("allocate_lane_state")
    assert "pools" not in kwargs
    ((_, _, gkwargs),) = rig.model.named("generic_lane_layout")
    assert gkwargs == {"exclude_kv": True}


def test_import_skips_the_kv_admission_with_shared_pools(monkeypatch):
    rig = Rig(monkeypatch)
    decoder = rig.decoder
    decoder.prepare(rig.chain)
    rig.model.calls.clear()
    rig.events.clear()
    decoder.page_rows[1] = [3, 4]
    decoder.move_into_lane(1, 37)
    assert not rig.model.named("admit_lane_kv_paged")
    assert [c[0] for c in rig.model.calls] == ["admit_lane_position"]
    assert rig.events == [("import", 1, 37)]


def test_unshared_import_admits_the_kv(monkeypatch):
    rig = Rig(monkeypatch, shared=False)
    rig.decoder.prepare(rig.chain)
    rig.model.calls.clear()
    rig.decoder.move_into_lane(1, 37)
    assert len(rig.model.named("admit_lane_kv_paged")) == 1


def test_prepare_refuses_a_paging_mismatch(monkeypatch, expect_error):
    rig = Rig(monkeypatch, chain_paging=Qwen38LanePaging(64, 21, 128))
    with expect_error(ValueError, "paging"):
        rig.decoder.prepare(rig.chain)


def test_admit_passes_the_lane_page_table_to_the_prefill(monkeypatch):
    rig = Rig(monkeypatch)
    decoder = rig.decoder
    decoder.prepare(rig.chain)
    rig.events.clear()
    events = rig.events
    slot = SimpleNamespace(ple_context="ctx", committed=[1, 2, 3])
    import torch

    seen = {}

    def prefill_forward(**kwargs):
        events.append(("prefill",))
        seen.update(kwargs)
        return torch.tensor([7]), None

    decoder.vm = SimpleNamespace(
        prefill_forward=prefill_forward, slot=slot, release_request=lambda i: events.append(("release",))
    )
    assert decoder.admit(2, [1, 2, 3], page_count=2) == 7
    kinds = [e[0] for e in events]
    assert kinds.index("prefill") < kinds.index("import")
    assert "table" not in kinds
    ids = decoder.page_rows[2]
    assert len(ids) == 2 and 0 not in ids
    table = seen["page_table"]
    assert table.dtype == torch.int32 and tuple(table.shape) == (1, PAGING.max_blocks)
    assert table[0].tolist() == ids + [0] * (PAGING.max_blocks - 2)


def test_admit_releases_the_pages_when_the_prefill_fails(monkeypatch, expect_error):
    rig = Rig(monkeypatch)
    decoder = rig.decoder
    decoder.prepare(rig.chain)
    free = decoder.free_pages()

    def prefill_forward(**kwargs):
        raise RuntimeError("prefill failed")

    decoder.vm = SimpleNamespace(prefill_forward=prefill_forward)
    with expect_error(RuntimeError, "prefill failed"):
        decoder.admit(2, [1, 2, 3], page_count=2)
    assert decoder.page_rows[2] == []
    assert decoder.free_pages() == free
