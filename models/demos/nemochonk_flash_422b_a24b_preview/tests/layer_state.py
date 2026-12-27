# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Read the live logical state of one Flash layer outside timing."""

from pathlib import Path
from time import perf_counter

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
from models.demos.nemochonk_flash_422b_a24b_preview.tt.kv_layout import KvLayout, conv_from_records
from models.demos.nemochonk_flash_422b_a24b_preview.tt.migration import STAGE_COUNTS, build_table, migration_stages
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


def read_gdp(layout, history, carry):
    """Recover unpadded logical heads and convolution channels from their unique owners."""
    chips = torch.stack([ttnn.to_torch(d).reshape(3, 128, 64) for d in ttnn.get_device_tensors(carry)]).reshape(
        4, 4, 3, 128, 64
    )
    rec = torch.stack([chips[layout.head_owner(i)].T for i in range(40)]).float()
    hist = torch.stack([ttnn.to_torch(d).reshape(33, 3, 64) for d in ttnn.get_device_tensors(history)]).reshape(
        4, 4, 33, 3, 64
    )
    records = []
    for i in range(40):
        r, c, lane = layout.head_owner(i)
        for offset, width in ((0, 2), (6, 2), (12, 2), (18, 2), (24, 1), (27, 1), (30, 1)):
            records.extend(hist[r, c, offset + lane * width : offset + (lane + 1) * width])
    return rec, conv_from_records(torch.stack(records).float())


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
    table = build_table(cfg, lookup, users=stage.layout.slots)
    ids = {(m, c): u for m, c, u in _build_device_map(mesh, tuple(mesh.shape))}

    def read(layer, slot, length, *, start=0):
        assert layer in stage.layout.layers
        ttnn.synchronize_device(mesh)

        def pages(cid, positions):
            return _read_chunks(table, ids, cid, layer, slot, positions)

        return decode_layer(layer, length - start, stage.layout.geo, pages, start=start)

    return read
