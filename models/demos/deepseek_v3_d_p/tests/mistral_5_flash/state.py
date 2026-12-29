# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Physical Flash state fixtures shared by host tables, device readback and layer replay."""

from types import SimpleNamespace
from unittest.mock import patch

import ttnn
from models.demos.common.prefill.runners.migration import serialize_prebuilt_kv_chunk_table
from models.demos.deepseek_v3_d_p.tt.mistral_5_flash import migration
from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.kv_layout import KvLayout


def stages():
    from models.demos.deepseek_v3_d_p.tests.prefill_cases import gathered_stage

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
        return migration.build_table(cfg, layouts, state=state, users=users, depth=depth)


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
        for cid, count in enumerate(migration.stage_counts(lay)):
            metadata[cid][rank]["base_addr"] = base
            base += lay.slab_bank_bytes(cid, count, token_slots=slots)
        migration.validate_slab_ranges(lay, [slabs[rank]["base_addr"] for slabs in metadata], token_slots=slots)

    table = build_table(cfg, metadata, users=users, depth=depth)
    entries = table.total_entries()
    path = serialize_prebuilt_kv_chunk_table(table=table, path=str(tmp_path / "table.pb"))
    del table
    table = ttnn.experimental.disaggregation.import_from_protobuf_file(path)
    slabs = []
    for cid, pair in enumerate(metadata):
        stride = lay.rows // 32 if cid < 2 else (6 if cid == 2 else 33)
        stages_by_layer = [(range(rank * 26, (rank + 1) * 26), slab) for rank, slab in enumerate(pair)]
        slabs.append((lay.tokens(cid), lay.extent(cid), stride, list(address_pattern(lay, cid)), stages_by_layer))
    return SimpleNamespace(
        table=table, num_layers=52, token_layers=lay.dsa, state_layers=lay.gdp, slabs=slabs, entries=entries
    )


def stage_table(mesh, stage, state, cfg, path=None):
    from models.demos.common.prefill.runners.migration import allgather_kv_stage_layouts
    from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.stage import LAYERS_PER_STAGE

    layouts = allgather_kv_stage_layouts(mesh, migration.migration_stages(stage, state), tuple(mesh.shape))
    if len(layouts[0]) == 1:
        # Standalone 4x4 runs need disjoint peer IDs to build a complete table. Only local pages are read.
        rank = stage.layout.layers[0] // LAYERS_PER_STAGE
        peer = 1 - rank
        peer_id = ttnn.MeshId(1 + int(layouts[0][0]["fnids"][0][0].mesh_id))
        for stages in layouts:
            (local,) = stages
            local["rank"] = rank
            nodes = [[ttnn.FabricNodeId(peer_id, int(fid.chip_id)) for fid in row] for row in local["fnids"]]
            stages.insert(peer, dict(local, rank=peer, first_layer=peer * local["count"], fnids=nodes))
    return migration.build_table(
        cfg, layouts, state=state, users=stage.layout.slots, depth=stage.layout.max_seq, path=path
    )


def stage_reader(mesh, stage, state, cfg):
    """Decode local live pages through the actual producer UMD path."""
    from models.demos.common.prefill.runners.migration import local_device_map
    from models.demos.common.prefill.runners.prefill_producer import read_chunks
    from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.validation import decode_layer

    table = stage_table(mesh, stage, state, cfg)
    ids = local_device_map(mesh)

    def read(layer, slot, length, *, start=0):
        ttnn.synchronize_device(mesh)

        def pages(cid, positions):
            return read_chunks(table, ids, cid, layer, slot, positions)

        return decode_layer(layer, length - start, stage.layout.geo, pages, start=start)

    return read
