# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Read the live logical state of one Flash layer outside timing."""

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
from models.demos.nemochonk_flash_422b_a24b_preview.reference.config import load_config
from models.demos.nemochonk_flash_422b_a24b_preview.scripts.audit_export import audit_table
from models.demos.nemochonk_flash_422b_a24b_preview.tt.kv_layout import KvLayout
from models.demos.nemochonk_flash_422b_a24b_preview.tt.migration import STAGE_COUNTS
from models.demos.nemochonk_flash_422b_a24b_preview.tt.migration import build_table as build_cache_table
from models.demos.nemochonk_flash_422b_a24b_preview.tt.migration import migration_stages
from models.demos.nemochonk_flash_422b_a24b_preview.tt.validation import decode_layer


@torch.inference_mode()
def value_projections(ref, layer, streams):
    """Replay just the V path on the actual incoming residual, before and after storage."""
    from models.demos.nemochonk_flash_422b_a24b_preview.reference.model import fp8_roundtrip, lin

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
    from models.demos.nemochonk_flash_422b_a24b_preview.tt.kv_layout import KV_PITCH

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
        dsa=SimpleNamespace(
            kvpe=SimpleNamespace(storage=cache(0, 656, ttnn.fp8_e4m3)), index_key=cache(1, 128, ttnn.bfloat8_b)
        ),
        kda=SimpleNamespace(recurrent=None, convolution=None),
    )
    with patch.object(ttnn, "distributed_context_get_rank", return_value=0):
        return build_cache_table(cfg, layouts, state=state, users=users, depth=depth)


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
