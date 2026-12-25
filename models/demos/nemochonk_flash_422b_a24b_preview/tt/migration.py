# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Use K3.1's four state kinds with Flash layer rows and physical strides."""

import ttnn
from models.demos.common.prefill.runners.migration import KvCacheStage, serialize_prebuilt_kv_chunk_table
from models.demos.deepseek_v3_d_p.tt.runners.kv_chunk_table import KdaTableSpec, _dram_chunk_size_bytes, config_name
from models.demos.deepseek_v3_d_p.utils.kv_cache_utils import (
    populate_kv_chunk_address_table_block_cyclic,
    populate_kv_chunk_address_table_kda,
)

from .kv_layout import CONFIGS, KINDS, SNAPSHOT, KvLayout
from .stage import CHUNK, DEPTH

STAGE_COUNTS = (6, 6, 20, 20)


def validate_slab_ranges(layout, bases, *, token_slots=None):
    """All four slabs share each local bank. The high 32 address bits encode the bank ID."""
    intervals = []
    for cid, (base, count) in enumerate(zip(bases, STAGE_COUNTS, strict=True)):
        end = base + layout.slab_bank_bytes(cid, count, token_slots=token_slots)
        if base <= 0 or base % 64 or end > 1 << 32:
            raise ValueError(f"Invalid DRAM base, alignment or end for {KINDS[cid]}")
        for other, (lo, hi) in enumerate(intervals):
            if base < hi and end > lo:
                raise ValueError(f"Overlapping DRAM allocations for {KINDS[other]} and {KINDS[cid]}")
        intervals.append((base, end))
    return intervals


def migration_stages(stage, state):
    """Gather only real state. F4's extra token scratch slot is never exported."""
    rank = stage.layout.layers[0] // 26
    tensors = (state.dsa.kvpe.storage, state.dsa.index_key, state.kda.recurrent, state.kda.convolution)
    for cid, t in enumerate(tensors[:2]):
        if _dram_chunk_size_bytes(t) != stage.layout.record_bytes(cid):
            raise ValueError("Token page pitch does not match the Flash allocation")
    state.kda.validate_physical_layout()
    bases = [int(t.buffer_address()) for t in tensors]
    validate_slab_ranges(stage.layout, bases, token_slots=stage.token_slots())
    return [KvCacheStage(base, rank * n, n) for base, n in zip(bases, STAGE_COUNTS, strict=True)]


def _validate(layouts, layout):
    if len(layouts) != 4:
        raise ValueError("Expected KVPE, index, recurrent and convolution slabs")
    for stages, count in zip(layouts, STAGE_COUNTS, strict=True):
        if len(stages) != 2:
            raise ValueError("Both 4x4 stages must participate")
        for rank, stage in enumerate(stages):
            if (stage["rank"], stage["num_banks"], stage["first_layer"], stage["count"]) != (
                rank,
                8,
                rank * count,
                count,
            ):
                raise ValueError("Wrong rank, bank count or compact layer range")
            if stage["fnids"] != layouts[0][rank]["fnids"] or stage["host_tag"] != layouts[0][rank]["host_tag"]:
                raise ValueError("Inconsistent stage ownership")
    for rank in (0, 1):
        validate_slab_ranges(layout, [slabs[rank]["base_addr"] for slabs in layouts])
    ids = [(int(fid.mesh_id), int(fid.chip_id)) for stage in layouts[0] for row in stage["fnids"] for fid in row]
    if any(len(s["fnids"]) != 4 or any(len(r) != 4 for r in s["fnids"]) for s in layouts[0]):
        raise ValueError("Expected 4x4 metadata")
    if len(ids) != 32 or len(set(ids)) != 32:
        raise ValueError("Expected disjoint 4x4 meshes")


def build_table(cfg, stage_layouts, *, users, depth=DEPTH):
    """Rank zero consumes allgather_kv_stage_layouts in migration_stages order."""
    lay = KvLayout(cfg, (4, 4), range(52), CHUNK, depth, users)
    _validate(stage_layouts, lay)
    d = ttnn.experimental.disaggregation
    configs = {}
    for cid, kind in enumerate(KINDS):
        name = config_name(cid, len(KINDS))
        c = d.KvChunkAddressTableConfig()
        c.num_layers = 52
        c.max_sequence_length = lay.extent(cid)
        c.num_slots = users
        c.chunk_n_tokens = lay.tokens(cid)
        c.chunk_size_bytes = lay.record_bytes(cid)
        if kind in SNAPSHOT:
            c.tensor_type = d.KvChunkTensorType.Snapshot
        configs[name] = c
    table = d.KvChunkAddressTable(configs)
    kda = KdaTableSpec(lay.geo, None, None, stage_layouts[2], stage_layouts[3], lay.gdp)
    for cid, name in enumerate(CONFIGS):
        if table.config_id_of(name) != cid:
            raise ValueError("Unexpected config order")
        kind = KINDS[cid]
        if kind in SNAPSHOT:
            populate_kv_chunk_address_table_kda(
                table,
                configs[name],
                (4, 4),
                0,
                1,
                kda.geometry,
                kind,
                num_users=users,
                config_id=cid,
                stage_layout=kda.layout(kind),
                layer_rows=kda.layer_rows,
            )
        else:
            populate_kv_chunk_address_table_block_cyclic(
                table,
                configs[name],
                None,
                (4, 4),
                lay.padded_extent,
                0,
                None,
                lay.record_bytes(cid),
                num_users=users,
                config_id=cid,
                layer_rows=lay.dsa,
                tp_axis=1,
                stage_layout=stage_layouts[cid],
                chunk_size_global=CHUNK,
                logical_length=depth,
            )
    return table


def serialize_table(cfg, stage_layouts, *, users, path):
    return serialize_prebuilt_kv_chunk_table(table=build_table(cfg, stage_layouts, users=users), path=path)
