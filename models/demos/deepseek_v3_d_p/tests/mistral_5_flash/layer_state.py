# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Read the live logical state of one Flash layer outside timing."""

from collections import Counter
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

import torch

import ttnn
from models.demos.common.prefill.runners.migration import (
    _build_device_map,
    allgather_kv_stage_layouts,
    serialize_prebuilt_kv_chunk_table,
)
from models.demos.common.prefill.runners.prefill_producer import _read_chunks
from models.demos.deepseek_v3_d_p.reference.mistral_5_flash.config import load_config
from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.kv_layout import CONFIGS, KINDS, KvLayout
from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.migration import STAGE_COUNTS
from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.migration import build_table as build_cache_table
from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.migration import migration_stages, validate_slab_ranges
from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.validation import decode_layer


@torch.inference_mode()
def value_projections(ref, layer, streams):
    """Replay just the V path on the actual incoming residual, before and after storage."""
    from models.demos.deepseek_v3_d_p.reference.mistral_5_flash.model import fp8_roundtrip, lin

    if streams.ndim != 2 or streams.size(1) != ref.H or streams.size(0) % ref.S or not streams.numel():
        raise ValueError("Expected complete residual streams for DSA values")
    norm = ref.component(layer, "attn_norm")(None, streams.float())
    weight = ref.w[layer]["attention.wv.weight"]
    incoming = lin(norm, weight)
    # Each TP slice has a multiple of 16 columns. Match the column groups of
    # the transposed Q/V/K weight, and keep the reference products in FP32.
    tiles = ttnn.from_torch(weight.T.float().contiguous(), dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT)
    packed = ttnn.to_torch(tiles).float().T.contiguous()
    projected = lin(norm.bfloat16().float(), packed).bfloat16().float()
    return dict(
        incoming=incoming, cache_only=fp8_roundtrip(incoming), projection=projected, packed=fp8_roundtrip(projected)
    )


def stages():
    def stage(i, rank, count):
        return dict(
            rank=rank,
            first_layer=rank * count,
            count=count,
            host_tag=42,
            num_banks=8,
            # Space for the small fixture and its private scratch. Full-depth cases use the actual pitches.
            base_addr=(1, 4, 5, 6)[i] * 0x10000000 + rank * 0x08000000,
            fnids=[[ttnn.FabricNodeId(ttnn.MeshId(rank), 4 * r + c) for c in range(4)] for r in range(4)],
        )

    return [[stage(i, r, n) for r in range(2)] for i, n in enumerate((6, 6, 20, 20))]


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
            yield row * 4 + col, (local - (0, 3, 6, 8)[row]) * width + part


def audit_table(table, lay, nodes, *, forward_chunks=1, bases=None):
    """Check all live records and require zero bytes in the unused layer/config pairs."""
    d = ttnn.experimental.disaggregation
    if forward_chunks not in (1, 4) or table.num_configs() != 4:
        raise ValueError("Expected Flash F1 or F4 with four configs")
    if [len(row) for row in nodes] != [16, 16] or len(set(nodes[0] + nodes[1])) != 32:
        raise ValueError("Expected two disjoint 4x4 stages")
    by_chip = {chip: i for i, chip in enumerate(nodes[0] + nodes[1])}
    groups = {}

    def owner(group):
        if group not in groups:
            ids = list(table.get_device_group(group).fabric_node_ids)
            if len(ids) != 1:
                raise ValueError("State records must have one physical owner")
            groups[group] = by_chip[(int(ids[0].mesh_id), int(ids[0].chip_id))]
        return groups[group]

    result = []
    for rank in range(2):
        layers = range(26 * rank, 26 * (rank + 1))
        live = [[i for i in layers if i in lay.config_layers(cid)] for cid in range(4)]
        if tuple(map(len, live)) != STAGE_COUNTS:
            raise ValueError("Unexpected model layout")
        origins = [table.lookup(ids[0], 0, 0, cid).noc_addr for cid, ids in enumerate(live)]
        if bases is not None and list(bases[rank]) != origins:
            raise ValueError("Table addresses differ from the supplied stage allocation")
        validate_slab_ranges(lay, origins, token_slots=lay.slots + (forward_chunks == 4))
        for cid, name in enumerate(CONFIGS):
            c, size = table.config(cid), lay.record_bytes(cid)
            kind = d.KvChunkTensorType.Kv if cid < 2 else d.KvChunkTensorType.Snapshot
            actual = (
                table.config_name(cid),
                c.num_layers,
                c.num_slots,
                c.tensor_type,
                c.chunk_n_tokens,
                c.chunk_size_bytes,
                c.max_sequence_length,
            )
            if actual != (name, 52, lay.slots, kind, lay.tokens(cid), size, lay.extent(cid)):
                raise ValueError(f"Wrong table configuration for {KINDS[cid]}")
            pattern = list(_pattern(lay, cid))
            stride = lay.rows // 32 if cid < 2 else (6 if cid == 2 else 33)
            hits = Counter()
            for layer in layers:
                for slot in range(lay.slots):
                    rows = table.lookup_range(layer, 0, lay.extent(cid), slot, cid)
                    if layer not in live[cid]:
                        if any(x.size_bytes for x in rows):
                            raise ValueError(f"Unexpected bytes for inactive layer {layer} config {name}")
                        continue
                    offset = (slot * len(live[cid]) + live[cid].index(layer)) * stride
                    for i, (row, (chip, page)) in enumerate(zip(rows, pattern, strict=True)):
                        address, bank = divmod(offset + page, 8)
                        address = (bank << 32) + origins[cid] + address * size
                        if (
                            row.noc_addr != address
                            or row.size_bytes != size
                            or owner(row.device_group_index) != 16 * rank + chip
                        ):
                            raise ValueError(f"Wrong owner or address at {rank=} {cid=} {layer=} {slot=} record={i}")
                        hits[chip] += 1
            result.append(dict(rank=rank, entries=sum(hits.values()), owners=len(hits)))
    return result


def verify_table(tmp_path, *, users, depth, width=1):
    start = perf_counter()
    cfg = load_config(Path(__file__).resolve().parent / "fixtures")
    metadata = stages()
    lay = KvLayout(cfg, range(52), depth, users)
    # Pack disjoint slabs from their real pitches and account for the F4 scratch slot.
    for rank in range(2):
        base = (64 + rank) << 20
        for cid, count in enumerate(STAGE_COUNTS):
            metadata[cid][rank]["base_addr"] = base
            base += lay.slab_bank_bytes(cid, count, token_slots=users + (width == 4))
    table = build_table(cfg, metadata, users=users, depth=depth)
    built = perf_counter()
    path = serialize_prebuilt_kv_chunk_table(table=table, path=str(tmp_path / "table.pb"))
    encoded = perf_counter()
    entries = table.total_entries()
    del table
    table = ttnn.experimental.disaggregation.import_from_protobuf_file(path)
    print(
        f"Flash table entries={entries} bytes={Path(path).stat().st_size} build={built-start:.3f} encode={encoded-built:.3f} decode={perf_counter()-encoded:.3f}"
    )
    assert table.total_entries() == entries
    assert [table.config(i).num_layers for i in range(4)] == [len(cfg["layer_types"])] * 4
    nodes = [[(int(fid.mesh_id), int(fid.chip_id)) for row in stage["fnids"] for fid in row] for stage in metadata[0]]
    bases = [[slabs[rank]["base_addr"] for slabs in metadata] for rank in (0, 1)]
    report = audit_table(table, lay, nodes, bases=bases, forward_chunks=width)
    assert len(report) == 8
    for rank in (0, 1):
        assert [r["entries"] for r in report if r["rank"] == rank] == [
            users * count * lay.segments(cid) for cid, count in enumerate(STAGE_COUNTS)
        ]
    return table, report


def live_table(mesh, stage, state, cfg):
    """Read only this stage's live pages using the Blaze producer and its physical mapping."""
    rank = stage.layout.layers[0] // 26
    live = allgather_kv_stage_layouts(mesh, migration_stages(stage, state), tuple(mesh.shape))
    if len(live[0]) == 1:
        # Standalone tests only supply metadata for their local stage. No remote pages may be read.
        lookup = stages()
        for cid, (meta,) in enumerate(live):
            lookup[cid][rank] = dict(meta, rank=rank)
            # A stand-alone 4x4 test always has local mesh id zero.
            lookup[cid][1 - rank]["fnids"] = [
                [ttnn.FabricNodeId(ttnn.MeshId(1 + int(meta["fnids"][0][0].mesh_id)), 4 * r + c) for c in range(4)]
                for r in range(4)
            ]
    else:
        lookup = live
    if len(live[0]) == 1 and rank == 1:
        # The standalone tail has physical rank zero and describes a synthetic first stage.
        table = build_table(cfg, lookup, users=stage.layout.slots)
    else:
        table = build_cache_table(cfg, lookup, state=state, users=stage.layout.slots)
    ids = {(m, c): u for m, c, u in _build_device_map(mesh, tuple(mesh.shape))}

    def read(layer, slot, length, *, start=0):
        assert layer in stage.layout.layers
        ttnn.synchronize_device(mesh)

        def pages(cid, positions):
            return _read_chunks(table, ids, cid, layer, slot, positions)

        return decode_layer(layer, length - start, stage.layout.geo, pages, start=start)

    return read
