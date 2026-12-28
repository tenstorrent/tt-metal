# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Independent owner and page checks for the 6 DSA / 20 three-update layers on each Flash stage."""

from functools import cache
from types import SimpleNamespace
from unittest.mock import patch

import ttnn
from models.demos.common.prefill.runners.migration import serialize_prebuilt_kv_chunk_table
from models.demos.deepseek_v3_d_p.reference.mistral_5_flash.config import load_config
from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.kv_layout import KvLayout
from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.migration import build_table as build_cache_table
from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.migration import stage_counts, validate_slab_ranges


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


def _pattern(lay, cid):
    """Owner and page of each record for layer zero of a compact slab, slot zero."""
    if cid < 2:
        for i in range(lay.segments(cid)):
            r, c, bank, page = lay.kv_record(0, 32 * i)
            yield r * 4 + c, page * 8 + bank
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


def verify_table(tmp_path, config, *, users, depth, width):
    cfg = load_config(config)
    lay = KvLayout(cfg, range(52), depth, users)
    assert [lay.tokens(i) for i in range(4)] == [32, 32, 352, 64]
    assert [lay.extent(i) for i in range(4)] == [depth, depth, 28160, 28160]
    assert [lay.segments(i) for i in (2, 3)] == [80, 440]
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
    assert table.total_entries() == entries and table.num_configs() == 4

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
        pattern = list(_pattern(lay, cid))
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
    return table, lay.dsa, lay.gdp
