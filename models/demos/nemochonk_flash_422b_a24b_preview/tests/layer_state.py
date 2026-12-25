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

    def read(layer, slot, length):
        assert layer in stage.layout.layers
        ttnn.synchronize_device(mesh)

        def pages(cid, positions):
            return _read_chunks(table, ids, cid, layer, slot, positions)

        return decode_layer(layer, length, stage.layout.geo, pages)

    return read
