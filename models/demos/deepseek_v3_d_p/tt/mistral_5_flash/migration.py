# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Use K3.1's four state kinds with Flash layer rows and physical strides."""

from models.demos.common.prefill.runners.migration import KvCacheStage
from models.demos.deepseek_v3_d_p.tt.runners.kv_chunk_table import (
    KdaTableSpec,
    _dram_chunk_size_bytes,
    build_and_serialize_kv_chunk_table,
)

from .kv_layout import KINDS, KvLayout
from .stage import CHUNK, DEPTH, LAYERS_PER_STAGE


def stage_counts(layout):
    """Compact slab rows on a single stage, from a local or combined layout."""

    def counts(layers):
        return tuple(len(layers.intersection(layout.config_layers(i))) for i in range(len(KINDS)))

    local = counts(set(layout.layers[:LAYERS_PER_STAGE]))
    if len(layout.layers) > LAYERS_PER_STAGE and counts(set(layout.layers[LAYERS_PER_STAGE:])) != local:
        raise ValueError("Expected equal compact slab counts on both stages")
    return local


def validate_slab_ranges(layout, bases, *, token_slots=None):
    """All four slabs share each local bank. The high 32 address bits encode the bank ID."""
    intervals = []
    for cid, (base, count) in enumerate(zip(bases, stage_counts(layout), strict=True)):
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
    rank = stage.layout.layers[0] // LAYERS_PER_STAGE
    tensors = (state.kvpe.storage, state.index, state.kda_states.recurrent, state.kda_states.convolution)
    for cid, t in enumerate(tensors[:2]):
        if _dram_chunk_size_bytes(t) != stage.layout.record_bytes(cid):
            raise ValueError("Token page pitch does not match the Flash allocation")
    state.kda_states.validate_physical_layout()
    bases = [int(t.buffer_address()) for t in tensors]
    validate_slab_ranges(stage.layout, bases, token_slots=stage.token_slots())
    return [KvCacheStage(base, rank * n, n) for base, n in zip(bases, stage_counts(stage.layout), strict=True)]


def _validate(layouts, layout):
    if len(layouts) != 4:
        raise ValueError("Expected KVPE, index, recurrent and convolution slabs")
    for stages, count in zip(layouts, stage_counts(layout), strict=True):
        if len(stages) != 2:
            raise ValueError("Both 4x4 stages must participate")
        for rank, stage in enumerate(stages):
            if (stage["rank"], stage["num_banks"], stage["first_layer"], stage["count"]) != (
                rank,
                layout.banks,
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


def build_table(cfg, stage_layouts, *, state, users, depth=DEPTH, path=None):
    """Publish active positions with the bank-aligned allocation stride, excluding F4 scratch."""
    layout = KvLayout(cfg, range(len(cfg["layer_types"])), depth, users)
    _validate(stage_layouts, layout)
    kvpe = state.kvpe
    kda = KdaTableSpec(
        layout.geo, state.kda_states.recurrent, state.kda_states.convolution, *stage_layouts[2:], layout.gdp
    )
    return build_and_serialize_kv_chunk_table(
        mesh_device=kvpe.storage.device(),
        kvpe_cache=kvpe,
        index_kv_cache=state.index,
        kda=kda,
        seq_len=layout.padded_extent,
        logical_length=depth,
        num_layers=len(layout.layers),
        mesh_shape=(layout.sp, layout.tp),
        sp_axis=0,
        tp_axis=1,
        num_users=users,
        chunk_size_global=CHUNK,
        path=path,
        stage_layouts=stage_layouts[:2],
        layer_rows=layout.dsa,
        index_layer_ids=layout.dsa,
    )
