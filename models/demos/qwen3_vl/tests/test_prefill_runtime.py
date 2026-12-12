# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Host-only checks of the Qwen3-VL prefill runtime's text path: prefix reuse, the request-only failure of a prefix
this prefill never computed, and the KV chunk table's config layout. No device: the prefill, the publish and the
table API are stand-ins."""

from types import SimpleNamespace

import pytest
import torch

from models.demos.qwen3_vl.tt.runners import kv_table
from models.demos.qwen3_vl.tt.runners.runtime import TtQwen3VLPrefillRuntime, UnservableChunk

LAYERS = 36


class FakePrefill:
    block_size = 32

    def __init__(self):
        self.calls = []

    def prefill(self, ids, n_prefill):
        self.calls.append((ids.clone(), n_prefill))
        return SimpleNamespace(rope_delta=0, timings={})


class RecordingSink:
    def __init__(self):
        self.events = []

    def layers_completed(self, layer_start, layer_end, slot_id, actual_start, actual_end):
        self.events.append(("layers", layer_start, layer_end, slot_id, actual_start, actual_end))

    def chunk_failed(self, slot_id, pos_start, pos_end):
        self.events.append(("failed", slot_id, pos_start, pos_end))


def runtime(sink=None):
    rt = TtQwen3VLPrefillRuntime(
        mesh_device=None, prefill=FakePrefill(), config=SimpleNamespace(max_seq_len=4096, num_users=1)
    )
    rt.exports = []
    rt._export = lambda kv, *, slot, n: rt.exports.append((slot, n))
    if sink is not None:
        rt.set_layer_completion_sink(sink)
    return rt


def run_chunk(rt, ids, start, end, slot=0):
    tensor = object()
    rt._host_ids = (tensor, torch.as_tensor(ids, dtype=torch.int32)[None])
    return rt.prefill_chunk(
        tensor, SimpleNamespace(num_layers=LAYERS), slot_id=slot, actual_start=start, actual_end=end
    )


def test_text_chunk_prefills_publishes_and_reports():
    sink = RecordingSink()
    rt = runtime(sink)
    ids = list(range(100, 140))
    assert run_chunk(rt, ids, 0, 40) is None
    ((got, n),) = rt.prefill.calls
    assert got.tolist() == ids and n == 40
    assert rt.exports == [(0, 40)]
    assert sink.events == [("layers", 0, LAYERS, 0, 0, 40)]


def test_prefix_reuse_recomputes_the_slots_last_prompt():
    sink = RecordingSink()
    rt = runtime(sink)
    first = list(range(100, 140))
    run_chunk(rt, first, 0, 40)
    tail = list(range(500, 520))
    run_chunk(rt, tail, 32, 52)  # the decode holds [0, 32)
    got, n = rt.prefill.calls[-1]
    assert got.tolist() == first[:32] + tail and n == 52
    assert rt.exports[-1] == (0, 52)
    assert sink.events[-1] == ("layers", 0, LAYERS, 0, 32, 52)


def test_unknown_prefix_fails_only_its_request():
    sink = RecordingSink()
    rt = runtime(sink)
    run_chunk(rt, list(range(100, 140)), 0, 40)
    run_chunk(rt, list(range(20)), 64, 84)  # a prefix of 64 positions; this prefill computed 40
    # the request fails, every layer of the chunk is still reported, nothing is computed, the slot's history goes
    assert sink.events[-2:] == [("failed", 0, 64, 84), ("layers", 0, LAYERS, 0, 64, 84)]
    assert len(rt.prefill.calls) == 1 and rt.exports == [(0, 40)]
    assert 0 not in rt._history


def test_unknown_prefix_raises_without_a_sink():
    with pytest.raises(UnservableChunk, match="resumes a prefix"):
        run_chunk(runtime(), list(range(20)), 32, 52)


def test_chunk_inputs_it_does_not_take_are_refused():
    rt = runtime(RecordingSink())
    with pytest.raises(NotImplementedError, match="media_refs"):
        rt.prefill_chunk(object(), None, slot_id=0, actual_start=0, actual_end=32, media_refs=[object()])


class FakeDisagg:
    class KvChunkAddressTableConfig(SimpleNamespace):
        pass

    class KvCacheLocation(SimpleNamespace):
        pass

    class KvChunkTensorType:
        Snapshot = "snapshot"

    class KvChunkAddressTable:
        def __init__(self, configs):
            self.configs, self.groups, self.entries = configs, [], {}

        def add_device_group(self, members):
            self.groups.append(list(members))
            return len(self.groups) - 1

        def set_fabric_node_host(self, fid, host_name):
            pass

        def set(self, layer, position, slot, loc, config_id):
            self.entries[(config_id, layer, position, slot)] = loc


def test_table_configs_and_addresses():
    users, seq, hd, nb, base = 2, 128, 128, 8, 1 << 20
    fnids = [[f"chip{c}" for c in range(kv_table.TP)]]
    stage = dict(first_layer=0, count=LAYERS, base_addr=base, num_banks=nb, host_name="h", fnids=fnids)
    table = kv_table.build_table(
        stage_layouts=[[stage]] * 3, num_users=users, max_seq_len=seq, head_dim=hd, num_layers=LAYERS, disagg=FakeDisagg
    )
    names = list(table.configs)
    assert names == [f"{i:02d}" for i in range(17)]
    assert [kv_table.cache_kind(i) for i in range(17)] == ["kv"] * 16 + ["slot_params"]
    slot_cfg = table.configs["16"]
    assert slot_cfg.tensor_type == "snapshot" and slot_cfg.max_sequence_length == kv_table.SLOT_WINDOW
    chunks = seq // kv_table.CHUNK_TOKENS
    kv_entries = 16 * users * LAYERS * chunks
    slot_entries = kv_table.TP * users * LAYERS
    assert len(table.entries) == kv_entries + slot_entries
    # v head 5 = chip 2, local head 1; slot 1, layer 3, chunk 2: batch row (1 * 36 + 3) * 2 + 1, 32-token chunks
    # round robin over the banks
    loc = table.entries[(8 + 5, 3, 2 * kv_table.CHUNK_TOKENS, 1)]
    s = ((1 * LAYERS + 3) * 2 + 1) * chunks + 2
    assert loc.noc_addr == ((s % nb) << 32) | (base + (s // nb) * kv_table.kv_chunk_bytes(hd))
    assert table.groups[loc.device_group_index] == ["chip2"]
