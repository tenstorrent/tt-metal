# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

from functools import cache
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

import ttnn
from models.demos.common.prefill.runners.migration import serialize_prebuilt_kv_chunk_table
from models.demos.deepseek_v3_d_p.tests.prefill_cases.mistral_5_flash import NAME, table_cases, worker_state
from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.kv_layout import CONFIGS, KvLayout
from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.migration import build_table as build_cache_table
from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.migration import stage_counts, validate_slab_ranges
from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.validation import count_worker_output


def stages():
    from models.demos.deepseek_v3_d_p.tests.test_kv_chunk_table import gathered_stage

    return [
        [gathered_stage((4, 4), r, r * n, n, base * 0x10000000 + r * 0x08000000) for r in (0, 1)]
        for base, n in zip((1, 4, 5, 6), (6, 6, 20, 20), strict=True)
    ]


def build_table(cfg, layouts, *, users, depth=1048576):
    """Supply the same tensor metadata to the production builder without allocating a Galaxy."""
    from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.kv_layout import KV_PITCH

    def cache(i, width, dtype):
        return SimpleNamespace(
            shape=(1, 1, 32, width),
            dtype=dtype,
            layout=ttnn.ROW_MAJOR_LAYOUT if not i else ttnn.TILE_LAYOUT,
            device=lambda: None,
            buffer_aligned_page_size=lambda: KV_PITCH,
            buffer_address=lambda: layouts[i][0]["base_addr"],
            tensor_topology=lambda: SimpleNamespace(
                distribution_shape=lambda: (4, 4), placements=lambda: [ttnn.PlacementShard(2)] * 2
            ),
        )

    state = SimpleNamespace(
        kvpe=SimpleNamespace(storage=cache(0, 656, ttnn.fp8_e4m3)),
        index=cache(1, 128, ttnn.bfloat8_b),
        kda_states=SimpleNamespace(recurrent=None, convolution=None),
    )
    with patch.object(ttnn, "distributed_context_get_rank", return_value=0):
        return build_cache_table(cfg, layouts, state=state, users=users, depth=depth)


def address_pattern(lay, cid):
    """Owner and page of each record for layer zero of a compact slab, slot zero."""
    if cid < 2:
        # Derive the physical owner and its local record from the 4x4 layout,
        # independently of the production table builder. Five records per chip.
        for i in range(lay.segments(cid)):
            chunk, within = divmod(i, 80)
            chip, record = divmod(within, 5)
            yield chip, 5 * chunk + record
    else:
        # Reconstruct physical rows independently of the KDA table writer. The last
        # two SP rows each store two live head lanes and one inactive lane per column.
        width = 2 if cid == 2 else 11
        for i in range(lay.segments(cid)):
            head, part = divmod(i, width)
            col, local = divmod(head, 10)
            row = 0 if local < 3 else 1 if local < 6 else 2 if local < 8 else 3
            lane = local - (0, 3, 6, 8)[row]
            if cid == 2:
                page = lane * width + part
            elif part < 8:  # Q and the three K updates, two pages per head
                page = 6 * (part // 2) + 2 * lane + part % 2
            else:  # three V updates, one page per head
                page = 24 + 3 * (part - 8) + lane
            yield row * 4 + col, page


def host_table(tmp_path, cfg, *, users, depth, width):
    lay = KvLayout(cfg, range(52), depth, users)
    metadata = stages()
    slots = users + (width == 4)
    for rank in (0, 1):
        base = (64 + rank) << 20
        for cid, count in enumerate(stage_counts(lay)):
            metadata[cid][rank]["base_addr"] = base
            base += lay.slab_bank_bytes(cid, count, token_slots=slots)
        validate_slab_ranges(lay, [slabs[rank]["base_addr"] for slabs in metadata], token_slots=slots)

    table = build_table(cfg, metadata, users=users, depth=depth)
    entries = table.total_entries()
    path = serialize_prebuilt_kv_chunk_table(table=table, path=str(tmp_path / "table.pb"))
    del table
    table = ttnn.experimental.disaggregation.import_from_protobuf_file(path)
    return table, lay, metadata, entries


@pytest.mark.parametrize("model,profile", list(table_cases(NAME)))
def test_flash_layout_addresses(tmp_path, cfg, model, profile):
    """Check each NoC address, including empty layer rows and the F4 scratch boundary."""
    table, lay, metadata, entries = host_table(tmp_path, cfg, **profile)
    users, depth = profile["users"], profile["depth"]
    assert table.total_entries() == entries and table.num_configs() == 4
    assert [lay.tokens(i) for i in range(4)] == [32, 32, 352, 64]
    assert [lay.extent(i) for i in range(4)] == [depth, depth, 28160, 28160]
    assert [lay.segments(i) for i in (2, 3)] == [80, 440]

    @cache
    def owner(group):
        (node,) = table.get_device_group(group).fabric_node_ids
        return int(node.mesh_id), int(node.chip_id)

    total = 0
    for cid, slabs in enumerate(metadata):
        desc = table.config(cid)
        size = lay.record_bytes(cid)
        assert (desc.num_layers, desc.chunk_n_tokens, desc.max_sequence_length) == (
            52,
            lay.tokens(cid),
            lay.extent(cid),
        )
        pattern = list(address_pattern(lay, cid))
        stride = lay.rows // 32 if cid < 2 else (6 if cid == 2 else 33)
        for rank, slab in enumerate(slabs):
            layers = range(26 * rank, 26 * (rank + 1))
            live = [i for i in layers if i in lay.config_layers(cid)]
            assert len(live) == slab["count"]
            owners = set()
            for layer in layers:
                for slot in range(users):
                    rows = table.lookup_range(layer, 0, lay.extent(cid), slot, cid)
                    if layer not in live:
                        assert not any(row.size_bytes for row in rows)
                        continue
                    offset = (slot * len(live) + live.index(layer)) * stride
                    for row, (chip, page) in zip(rows, pattern, strict=True):
                        address, bank = divmod(offset + page, 8)
                        assert row.noc_addr == (bank << 32) + slab["base_addr"] + address * size
                        assert row.size_bytes == size and owner(row.device_group_index) == (rank, chip)
                        owners.add(chip)
                    total += len(rows)
            if depth == 1048576:
                assert owners == set(range(16))
    if depth == 1048576:
        assert total == 807_232 * users


@pytest.mark.parametrize("users", [1, 3, 16, 31, 32, 63, 64])
@pytest.mark.parametrize("width", [1, 4])
def test_allocation_and_capacity_agree(users, width, expect_error, cfg):
    lay = KvLayout(cfg, range(52), 1048576, users)
    token_slots = users + (width == 4)
    sizes = [lay.slab_bank_bytes(i, count, token_slots=token_slots) for i, count in enumerate(stage_counts(lay))]
    # Per bank, six layers each hold 52 groups of five records per slot. The 20 recurrent
    # layers store six FP32 bands and 33 BF16 history pages per chip, with no F4 scratch.
    records = token_slots * 6 * 52 * 5
    assert sizes == [
        records * 32 * 704,
        records * 4 * 1088,
        users * 20 * 6 // 8 * 16384,
        (users * 20 * 33 + 7) // 8 * 384,
    ]
    bases = [64 + sum(sizes[:i]) for i in range(4)]
    bounds = validate_slab_ranges(lay, bases, token_slots=token_slots)
    assert [hi - lo for lo, hi in bounds] == sizes
    for i in (1, 2, 3):
        overlap = bases.copy()
        overlap[i] -= 64
        with expect_error(ValueError, "Overlapping"):
            validate_slab_ranges(lay, overlap, token_slots=token_slots)
    if width == 1:
        with expect_error(ValueError, "Overlapping"):
            validate_slab_ranges(lay, bases, token_slots=users + 1)
    for bad in [1, (1 << 32) - sizes[3] + 64]:
        with expect_error(ValueError, "Invalid DRAM"):
            validate_slab_ranges(lay, [*bases[:3], bad], token_slots=token_slots)


def test_export_rejects_per_bank_alias_before_table_build(expect_error, cfg):
    for rank in (0, 1):
        metadata = stages()
        metadata[1][rank]["base_addr"] = metadata[0][rank]["base_addr"] + 0x10000000
        with expect_error(ValueError, "Overlapping DRAM allocations for kvpe and index"):
            build_table(cfg, metadata, users=16, depth=1048576)


def test_bad_layout(expect_error, cfg):
    # The total number of cache rows alone cannot establish the split.
    uneven = list(cfg["layer_types"])
    uneven[3], uneven[26] = uneven[26], uneven[3]
    with expect_error(ValueError, "equal compact slab counts"):
        build_table(dict(cfg, layer_types=uneven), stages(), users=1, depth=2560)

    metadata = stages()
    for slabs in metadata:
        slabs[1]["fnids"] = slabs[0]["fnids"]
    with expect_error(ValueError, "disjoint 4x4 meshes"):
        build_table(cfg, metadata, users=1, depth=2560)

    for key, value in (("count", 7), ("num_banks", 7), ("first_layer", 1), ("base_addr", 0), ("host_tag", 43)):
        metadata = stages()
        metadata[2][1][key] = value
        with expect_error(ValueError, "Wrong rank|Invalid DRAM base|Inconsistent stage ownership"):
            build_table(cfg, metadata, users=1, depth=2560)


@pytest.mark.parametrize(
    "rank,ranks,start,end,target,field",
    [
        (0, 1, 0, 52, 0, "gdp_state"),
        (0, 2, 0, 26, 23, "value"),
        (1, 2, 26, 52, 27, "value"),
    ],
)
def test_flash_state_verdict(tmp_path, monkeypatch, expect_error, rank, ranks, start, end, target, field, cfg):
    """Check all local fields and catch a scale error even when correlation is perfect."""
    import json

    from safetensors.torch import save_file

    from models.demos.common.prefill.adapter import get_adapter
    from models.demos.common.prefill.runners import prefill_producer as producer
    from models.demos.deepseek_v3_d_p.tt.mistral_5_flash import validation

    adapter = get_adapter("mistral_5_flash")
    monkeypatch.setattr(adapter, "load_hf_config", lambda: SimpleNamespace(**cfg))
    monkeypatch.setattr(producer, "ADAPTER", adapter)
    devices = {divmod(i, 16): i for i in range(32) if ranks == 1 or i // 16 == rank}
    monkeypatch.setattr(producer, "_read_device_map", lambda *args, **kwargs: devices)
    monkeypatch.setenv("PREFILL_PCC_SUMMARY_DIR", str(tmp_path))
    for name in ("PREFILL_PCC_GOLDEN_LEN", "PREFILL_KV_ERROR_BARS"):
        monkeypatch.delenv(name, raising=False)
    table = SimpleNamespace(num_configs=lambda: len(CONFIGS), config_name=CONFIGS.__getitem__)
    tokens = [5, 3, 7]
    (tmp_path / "manifest.json").write_text(json.dumps({"tokens": tokens, "chunk_size": 2560}))
    seen = []

    def decoded(layer, *_):
        seen.append(layer)
        return states[layer]

    def check():
        return producer._read_slot_kv_and_check_pcc(table, devices, 7, 3, tmp_path, rank=rank, num_ranks=ranks)

    metadata = tmp_path / "metadata.json"
    metadata.write_text(json.dumps({"token_ids": tokens[::-1]}))
    with expect_error(ValueError, "producer token IDs"):
        check()
    metadata.write_text(json.dumps({"token_ids": tokens}))
    stats = SimpleNamespace(resident={7: SimpleNamespace(real_len=3)})
    layers = list(range(start, end))
    reference = torch.arange(3).float()
    states = {}
    for i in layers:
        keys = ("key", "value", "index_key") if i in validation.FlashConfig.DSA_LAYERS else ("gdp_state", "conv_state")
        states[i] = {key: reference for key in keys}
        save_file({"post." + key: reference.clone() for key in keys}, tmp_path / f"0-L{i}.safetensors")
    monkeypatch.setattr(validation, "decode_layer", decoded)
    for scale in (2, 1):
        # Scaling changes NRMSE while preserving correlation. The shared PCC minimum alone cannot catch it.
        states[target][field] = reference * scale
        seen.clear()
        if scale == 1:
            assert check() == dict.fromkeys(("key", "value", "index_key", "gdp_state", "conv_state"), 1.0)
        else:
            with expect_error(ValueError, "slot 7 failed 1 state checks"):
                check()
        assert seen == layers
        ok = producer._verify_resident_slots(table, stats, 0.99, {7: tmp_path}, rank=rank, num_ranks=ranks)
        verdict = json.loads((tmp_path / f"rank{rank}.json").read_text())
        assert ok is verdict["ok"] is (scale == 1)
        assert verdict["min_pcc"] == 1.0 and verdict["slots_checked"] == 1
        checks = verdict["kv_error_bars"]
        assert checks["layers"] == layers and checks["lengths"] == {"7": 3}
        assert len(checks["failures"]) == scale - 1
        assert sum(len(fields["7"]) for fields in checks["measured"].values()) == 116 // ranks
        assert checks["measured"][str(target)]["7"][field] == {"pcc": 1.0, "nrmse": scale - 1}
    del states[target][field]
    with expect_error(ValueError, "Unexpected Flash state fields"):
        producer._verify_resident_slots(table, stats, 0.99, {7: tmp_path}, rank=rank, num_ranks=ranks)
    devices[rank, 15] = devices[rank, 14]
    with expect_error(ValueError, "distinct chips"):
        check()
    with expect_error(ValueError, "stage-local validators"):
        validation.validation_layers(devices, 0, 3)


@pytest.mark.parametrize("length", [1, 16, 31, 32, 33, 127, 128, 129, 159, 160, 161, 639, 640, 641, 1360, 2559, 2560])
def test_migration_live_rows(length):
    """A partial record can contain a previous request. Only the live rows belong to this slot."""
    import struct

    from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.kv_layout import BFP8_TILE_BYTES, KV_PITCH, RECORD
    from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.validation import decode_layer

    start = 19 * 2560
    expected = list(range(start, start + length, RECORD))
    records = [[bytearray(size) for _ in expected] for size in (RECORD * KV_PITCH, 4 * BFP8_TILE_BYTES)]

    def read(cid, positions):
        assert list(positions) == expected
        return [memoryview(page) for page in records[cid]]

    def mark_index(token):
        page, row = divmod(token, RECORD)
        face, r = 2 * (row // 16), row % 16
        buf = records[1][page]
        buf[face * 16 + r] = 127
        buf[64 + face * 256 + r * 16] = 64

    # The last real V and index key must survive, even when they share the padded record.
    page, row = divmod(length - 1, RECORD)
    records[0][page][row * KV_PITCH] = 0x38
    struct.pack_into("<f", records[0][page], row * KV_PITCH + 512, 1.0)
    mark_index(length - 1)
    result = decode_layer(3, length, None, read, start=start)
    assert {t.shape[0] for t in result.values()} == {length}
    assert result["value"][-1, 0] == result["index_key"][-1, 0] == 1

    if length % RECORD:
        records[0][-1][(length % RECORD) * KV_PITCH] = 0x7F
        mark_index(length)
        torch.testing.assert_close(decode_layer(3, length, None, read, start=start), result, atol=0, rtol=0)


def test_incomplete_migration_window(expect_error):
    from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.validation import decode_layer

    for offset, length in ((0, 0), (-32, 1), (1, 32)):
        with expect_error(ValueError, "record-aligned"):
            decode_layer(3, length, None, None, start=offset)
    with expect_error(ValueError, "missing or malformed page"):
        decode_layer(3, 32, None, lambda cid, positions: [bytes(32 * 704)])


def test_worker_rejects_invalid_extents(monkeypatch, expect_error):
    """Worker extents cannot include the F4 scratch slot or cross a reused slot's ownership."""
    state, _ = worker_state(monkeypatch, 16)
    for extent in ({16: 1}, {0: 0}, {0: 1048577}):
        with expect_error(ValueError, "Invalid Flash output extent"):
            count_worker_output(state, extent, None)
