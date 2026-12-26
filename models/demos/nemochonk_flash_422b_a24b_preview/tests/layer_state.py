# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Read the live logical state of one Flash layer outside timing."""

import torch

import ttnn
from models.demos.common.prefill.runners.migration import _build_device_map, allgather_kv_stage_layouts
from models.demos.common.prefill.runners.prefill_producer import _read_chunks
from models.demos.nemochonk_flash_422b_a24b_preview.tt.kv_layout import conv_from_records
from models.demos.nemochonk_flash_422b_a24b_preview.tt.migration import build_table, migration_stages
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
    return rec, conv_from_records(layout.geo, torch.stack(records).float())


def live_table(mesh, stage, state, cfg):
    """Read only this stage's live pages using the Blaze producer and its physical mapping."""
    rank = stage.layout.layers[0] // 26
    live = allgather_kv_stage_layouts(mesh, migration_stages(stage, state), tuple(mesh.shape))
    if len(live[0]) == 1:
        # Standalone tests only supply metadata for their local stage. No remote pages may be read.
        from models.demos.nemochonk_flash_422b_a24b_preview.tests.host.test_migration import stages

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
