# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

import ttnn
from models.demos.deepseek_v3_d_p.tt.runners import kv_chunk_table
from models.demos.deepseek_v3_d_p.utils.kv_cache_utils import assert_full_mesh_stripe_order


def test_glm_merged_table_config_names_survive_protobuf_round_trip(tmp_path, monkeypatch):
    cache = SimpleNamespace(
        shape=(1, 1, 32, 32),
        dtype=ttnn.bfloat8_b,
        buffer_address=lambda: 0x10000,
    )
    index_cache = SimpleNamespace(
        shape=(1, 1, 32, 32),
        dtype=ttnn.bfloat8_b,
        buffer_address=lambda: 0x20000,
    )
    stage_layouts = [[{"rank": 0, "first_layer": 0, "count": 1, "base_addr": base}] for base in (0x10000, 0x20000)]
    monkeypatch.setattr(kv_chunk_table, "populate_kv_chunk_address_table_block_cyclic", lambda **kwargs: None)
    monkeypatch.setattr(ttnn, "distributed_context_get_rank", lambda: 0)

    path = kv_chunk_table._build_and_serialize_merged_kv_chunk_table(
        mesh_device=None,
        caches=[("kvpe", cache), ("index", index_cache)],
        seq_len=32,
        num_layers=1,
        mesh_shape=(1, 1),
        sp_axis=0,
        tp_axis=1,
        num_users=1,
        path=str(tmp_path / "glm_merge_table.pb"),
        stage_layouts=stage_layouts,
    )
    table = ttnn.experimental.disaggregation.import_from_protobuf_file(path)

    assert [table.config_name(i) for i in range(table.num_configs())] == ["00", "01"]


@pytest.mark.parametrize("kv_row, snapshot_row", [(1, 0), (0, 1)], ids=["attention-last", "recurrent-last"])
def test_kimi_k3_kda_config_names_match_decode(tmp_path, monkeypatch, kv_row, snapshot_row):
    """KV Manager pairs configs by name; decode publishes K3 as "00"/"01"/"02"."""
    from models.demos.deepseek_v3_d_p.reference.kimi_k3_config import kimi_k3_kda_config
    from models.demos.deepseek_v3_d_p.tt.kda.state_adapter import KdaContractGeometry

    cache = SimpleNamespace(shape=(1, 1, 32, 32), dtype=ttnn.bfloat8_b, buffer_address=lambda: 0x10000)
    geometry = KdaContractGeometry.from_kda_config(kimi_k3_kda_config(), mesh_shape=(8, 4), sp_axis=0, tp_axis=1)
    kda_layout = [{"rank": 0, "first_layer": 0, "count": 1, "base_addr": 0x20000}]
    spec = kv_chunk_table.KdaTableSpec(
        geometry=geometry,
        recurrent=None,
        convolution=None,
        recurrent_layout=kda_layout,
        convolution_layout=kda_layout,
        layer_rows=[snapshot_row],
    )
    monkeypatch.setattr(kv_chunk_table, "populate_kv_chunk_address_table_block_cyclic", lambda **kwargs: None)
    monkeypatch.setattr(kv_chunk_table, "populate_kv_chunk_address_table_kda", lambda **kwargs: None)
    # The cache double has no topology; this test is about config names, not the KV layout.
    monkeypatch.setattr(kv_chunk_table, "is_tp_deduped_kv_cache", lambda *_: False)
    monkeypatch.setattr(ttnn, "distributed_context_get_rank", lambda: 0)

    path = kv_chunk_table._build_and_serialize_merged_kv_chunk_table(
        mesh_device=None,
        caches=[("kvpe", cache), ("kda_recurrent", spec), ("kda_convolution", spec)],
        seq_len=32,
        num_layers=2,
        mesh_shape=(8, 4),
        sp_axis=0,
        tp_axis=1,
        num_users=1,
        path=str(tmp_path / "k3_merge_table.pb"),
        stage_layouts=[[{"rank": 0, "first_layer": 0, "count": 1, "base_addr": 0x10000}]],
        kvpe_layer_rows=[kv_row],
    )
    table = ttnn.experimental.disaggregation.import_from_protobuf_file(path)

    assert [table.config_name(i) for i in range(table.num_configs())] == ["00", "01", "02"]
    # All configs share model layer numbers, including an empty KV row at the end of a hybrid stack.
    assert [table.config(i).num_layers for i in range(3)] == [2, 2, 2]
    # The KDA configs reach the KV Manager as one Snapshot window each; kvpe stays a token cache.
    tensor_type = ttnn.experimental.disaggregation.KvChunkTensorType
    assert [table.config(i).tensor_type for i in range(3)] == [
        tensor_type.Kv,
        tensor_type.Snapshot,
        tensor_type.Snapshot,
    ]
    assert [table.config(i).max_sequence_length for i in (1, 2)] == [36_864, 36_864]
    assert [table.config(i).chunk_n_tokens for i in (1, 2)] == [96, 64]


# ---- Kimi-K3.1: DSA index cache next to the KDA slabs ------------------------------------------------
# Host-only: the real populate walks run off gathered stage layouts, so no device is needed.
# 7 model layers: MLA (kvpe + DSA index) at 2 and 6, KDA elsewhere; split over two pipeline stages.
_K31_MLA_ROWS = [2, 6]
_K31_KDA_ROWS = [0, 1, 3, 4, 5]
_K31_KDA_LAST_ROWS = [*_K31_KDA_ROWS, 7]  # an 8-layer model that ends in KDA
# The stage layouts K3.1 runs: one 8x4 stage per galaxy (SP on axis 0, 5120-token chunks, TP-replicated table) and
# the manifest's 4x4 stage (SP on the axis-0 line, 2560-token chunks, KV TP-deduped over all 16 chips, as the
# runner allocates it).
_K31_LAYOUTS = [
    pytest.param(SimpleNamespace(mesh=(8, 4), sp_axis=0, chunk=5120, tp_deduped=False), id="8x4-sp0"),
    pytest.param(SimpleNamespace(mesh=(4, 4), sp_axis=0, chunk=2560, tp_deduped=True), id="4x4"),
]


def _k31_stage(layout, rank, first_layer, count, base_addr):
    rows, cols = layout.mesh
    return {
        "rank": rank,
        "first_layer": first_layer,
        "count": count,
        "base_addr": base_addr,
        "num_banks": 8,
        "host_tag": 0xABC0000 + rank,
        "fnids": [[ttnn.FabricNodeId(ttnn.MeshId(rank), r * cols + c) for c in range(cols)] for r in range(rows)],
    }


def _k31_table(
    tmp_path,
    monkeypatch,
    layout,
    name,
    *,
    index,
    kda,
    snapshot=False,
    kda_rows=_K31_KDA_ROWS,
    mla_rows=_K31_MLA_ROWS,
    alias_rows=None,
):
    """Build and round-trip a merged table over kvpe (+ the DSA index cache) (+ the KDA slabs) (+ DFlash2)."""
    from models.demos.deepseek_v3_d_p.reference.kimi_k3_config import kimi_k3_kda_config
    from models.demos.deepseek_v3_d_p.tt.kda.state_adapter import KdaContractGeometry

    sp_axis, tp_axis = layout.sp_axis, 1 - layout.sp_axis
    # The table reads the dedup layout from the kvpe cache's declared topology, which these doubles do not carry.
    monkeypatch.setattr(kv_chunk_table, "is_tp_deduped_kv_cache", lambda *_: layout.tp_deduped)
    monkeypatch.setattr(ttnn, "distributed_context_get_rank", lambda: 0)
    # Scaled-fp8 kvpe in decode's GLM format: one 704-byte row page per token, 22,528 B per 32 tokens.
    kvpe = SimpleNamespace(
        shape=(1, 1, 32, 704),
        dtype=ttnn.fp8_e4m3,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        buffer_aligned_page_size=lambda: 704,
        buffer_address=lambda: 0x1000_0000,
    )
    stage_layouts = [[_k31_stage(layout, 0, 0, 1, 0x1000_0000), _k31_stage(layout, 1, 1, 1, 0x1800_0000)]]
    index_kwargs = {}
    if index:
        index_kwargs = dict(
            index_kv_cache=SimpleNamespace(
                shape=(1, 1, 32, 128), dtype=ttnn.bfloat8_b, buffer_address=lambda: 0x2000_0000
            ),
            index_layer_ids=_K31_MLA_ROWS,  # every MLA layer owns its indexer
        )
        stage_layouts.append([_k31_stage(layout, 0, 0, 1, 0x2000_0000), _k31_stage(layout, 1, 1, 1, 0x2800_0000)])
    kda_spec = None
    if kda:
        kda_spec = kv_chunk_table.KdaTableSpec(
            geometry=KdaContractGeometry.from_kda_config(
                kimi_k3_kda_config(), mesh_shape=layout.mesh, sp_axis=sp_axis, tp_axis=tp_axis
            ),
            recurrent=None,
            convolution=None,
            recurrent_layout=[
                _k31_stage(layout, 0, 0, 3, 0x3000_0000),
                _k31_stage(layout, 1, 3, len(kda_rows) - 3, 0x3800_0000),
            ],
            convolution_layout=[
                _k31_stage(layout, 0, 0, 3, 0x4000_0000),
                _k31_stage(layout, 1, 3, len(kda_rows) - 3, 0x4800_0000),
            ],
            layer_rows=kda_rows,
        )
    path = kv_chunk_table.build_and_serialize_kv_chunk_table(
        mesh_device=None,
        kvpe_cache=SimpleNamespace(storage=kvpe),
        seq_len=layout.chunk,
        num_layers=7,
        mesh_shape=layout.mesh,
        sp_axis=sp_axis,
        tp_axis=tp_axis,
        num_users=2,
        chunk_size_global=layout.chunk,
        path=str(tmp_path / f"{name}.pb"),
        stage_layouts=stage_layouts,
        layer_rows=mla_rows,
        kda=kda_spec,
        kvpe_alias_rows=alias_rows,
        dflash_spec=kv_chunk_table.dflash_mla_spec(
            num_layers=5,
            latent_dim=576,
            stage_layout=[_k31_stage(layout, 1, 7, 5, 0x5000_0000)],
            tp_deduped=layout.tp_deduped,
            sliding_window=1024,
        )
        if snapshot
        else None,
        dflash_first_layer=7,
        **index_kwargs,
    )
    return ttnn.experimental.disaggregation.import_from_protobuf_file(path)


def _config_contents(table, config_id):
    """One config as plain data: its geometry and every (layer, slot) row resolved to addresses + replicas."""
    cfg = table.config(config_id)
    rows = {}
    for layer in range(cfg.num_layers):
        for slot in range(cfg.num_slots):
            rows[(layer, slot)] = [
                (
                    loc.noc_addr,
                    loc.size_bytes,
                    (
                        tuple(
                            (repr(fid), table.get_host(fid))
                            for fid in table.get_device_group(loc.device_group_index).fabric_node_ids
                        )
                        if loc.size_bytes
                        else ()
                    ),
                )
                for loc in table.lookup_range(layer, 0, cfg.max_sequence_length, slot, config_id)
            ]
    geometry = (
        cfg.num_layers,
        cfg.max_sequence_length,
        cfg.num_slots,
        cfg.chunk_n_tokens,
        cfg.chunk_size_bytes,
        cfg.tensor_type,
    )
    return geometry, rows


@pytest.mark.parametrize("layout", _K31_LAYOUTS)
def test_k31_dflash_snapshot_addresses(tmp_path, monkeypatch, layout):
    verifier = _k31_table(tmp_path, monkeypatch, layout, "verifier", index=True, kda=True)
    table = _k31_table(tmp_path, monkeypatch, layout, "dflash", index=True, kda=True, snapshot=True)
    assert [table.config_name(i) for i in range(table.num_configs())] == ["00", "01", "02", "03", "dflash_latent"]
    for i in range(4):
        assert _config_contents(table, i) == _config_contents(verifier, i)

    geometry, rows = _config_contents(table, 4)
    # One 32-token block contains 18 BFP8 tiles (576 / 32).
    block_bytes = 18 * 1088
    assert geometry == (12, 1024, 2, 32, block_bytes, ttnn.experimental.disaggregation.KvChunkTensorType.Snapshot)
    source = ((repr(ttnn.FabricNodeId(ttnn.MeshId(1), 0)), "host-0abc0001"),)
    for slot in range(2):
        for layer in range(7, 12):
            blocks = rows[layer, slot]
            assert len(blocks) == 32
            for block, loc in enumerate(blocks):
                # The ring interleaves pages across 8 banks in slot, layer, block order.
                page = (slot * 5 + layer - 7) * 32 + block
                address = ((page % 8) << 32) | (0x5000_0000 + page // 8 * block_bytes)
                assert loc == (address, block_bytes, source)


@pytest.mark.parametrize("layout", _K31_LAYOUTS)
def test_kimi_k31_index_and_kda_share_one_table(tmp_path, monkeypatch, layout):
    """K3.1 publishes 00 kvpe / 01 DSA index / 02 KDA recurrent / 03 KDA convolution, and each config is
    exactly what the kvpe+index (GLM-style DSA) table and the kvpe+KDA (K3) table publish on their own."""
    k31 = _k31_table(tmp_path, monkeypatch, layout, "k31", index=True, kda=True)
    dsa = _k31_table(tmp_path, monkeypatch, layout, "dsa", index=True, kda=False)
    k3 = _k31_table(tmp_path, monkeypatch, layout, "k3", index=False, kda=True)

    assert [k31.config_name(i) for i in range(k31.num_configs())] == ["00", "01", "02", "03"]
    tensor_type = ttnn.experimental.disaggregation.KvChunkTensorType
    assert [k31.config(i).tensor_type for i in range(4)] == [
        tensor_type.Kv,
        tensor_type.Kv,
        tensor_type.Snapshot,
        tensor_type.Snapshot,
    ]
    # Every config spans the model's layer axis, and the index rows sit at the MLA layers.
    assert [k31.config(i).num_layers for i in range(4)] == [7, 7, 7, 7]
    assert [k31.config(i).chunk_size_bytes for i in (0, 1)] == [22_528, 4 * 1088]
    index_geometry, index_rows = _config_contents(k31, 1)
    populated = sorted({layer for (layer, _), locs in index_rows.items() if any(loc[1] for loc in locs)})
    assert populated == _K31_MLA_ROWS

    for k31_id, (reference, ref_id) in enumerate([(dsa, 0), (dsa, 1), (k3, 1), (k3, 2)]):
        assert _config_contents(k31, k31_id) == _config_contents(reference, ref_id), f"config {k31_id:02d}"
    _assert_token_runs_on_their_sp_tp_chips(k31, layout)


@pytest.mark.parametrize("layout", _K31_LAYOUTS)
def test_hybrid_table_ending_in_kda_spans_every_layer(tmp_path, monkeypatch, layout):
    """MLA at 2 and 6, KDA at 7: every config spans 8 layers. Layer 7 has no token chunks, and the MLA rows keep
    the addresses they have in a table without KDA."""
    kda_rows = _K31_KDA_LAST_ROWS
    table = _k31_table(tmp_path, monkeypatch, layout, "kda_last", index=True, kda=True, kda_rows=kda_rows)
    tokens_only = _k31_table(tmp_path, monkeypatch, layout, "tokens", index=True, kda=False)

    assert [table.config(i).num_layers for i in range(4)] == [8, 8, 8, 8]
    for config_id, layers in enumerate([_K31_MLA_ROWS, _K31_MLA_ROWS, kda_rows, kda_rows]):
        _, rows = _config_contents(table, config_id)
        assert sorted({layer for (layer, _), locs in rows.items() if any(loc[1] for loc in locs)}) == layers
        if config_id < 2:
            _, expected = _config_contents(tokens_only, config_id)
            assert {key: rows[key] for key in expected} == expected


def test_alias_past_a_trailing_kda_layer(tmp_path, monkeypatch):
    layout = _K31_LAYOUTS[0].values[0]
    table = _k31_table(
        tmp_path, monkeypatch, layout, "alias", index=True, kda=True, kda_rows=_K31_KDA_LAST_ROWS, alias_rows={8: 6}
    )
    assert [table.config(i).num_layers for i in range(4)] == [9, 9, 9, 9]
    _, rows = _config_contents(table, 0)
    for slot in range(2):
        assert rows[8, slot] == rows[6, slot]
        assert not any(loc[1] for loc in rows[7, slot])


@pytest.mark.parametrize(
    "alias_rows", [{7: 6}, {8: 7}, {8: 3}], ids=["onto-kda-layer", "from-trailing-kda-layer", "from-inner-kda-layer"]
)
def test_alias_rows_must_not_use_kda_layers(tmp_path, monkeypatch, expect_error, alias_rows):
    layout = _K31_LAYOUTS[0].values[0]
    with expect_error(AssertionError, "past config 0's 8 layers and point at layers that hold KV"):
        _k31_table(
            tmp_path,
            monkeypatch,
            layout,
            "alias",
            index=True,
            kda=True,
            kda_rows=_K31_KDA_LAST_ROWS,
            alias_rows=alias_rows,
        )


@pytest.mark.parametrize("alias_rows", [None, {7: 1}], ids=["no-alias", "alias-over-kda-layer"])
def test_kda_layers_need_the_kvpe_layer_map(tmp_path, monkeypatch, expect_error, alias_rows):
    """Without the map config 0 spans its 2 dense rows; an alias that extends it must not hide that."""
    layout = _K31_LAYOUTS[0].values[0]
    with expect_error(AssertionError, "reaches layer 7 but config 0 spans 2 layers"):
        _k31_table(
            tmp_path,
            monkeypatch,
            layout,
            "no_map",
            index=False,
            kda=True,
            kda_rows=_K31_KDA_LAST_ROWS,
            mla_rows=None,
            alias_rows=alias_rows,
        )


def _assert_token_runs_on_their_sp_tp_chips(table, layout):
    """Each 32-token run of kvpe and index sits on the chips of its SP index s, the run's 1/sp of the chunk, at
    mesh coordinate s on the SP axis: all tp chips of that SP row when TP-replicated, and when TP-deduped only TP
    index t, the run's 1/(sp*tp) of the chunk: chip (s, t) with SP on mesh axis 0."""
    sp_axis = layout.sp_axis
    sp, tp = layout.mesh[sp_axis], layout.mesh[1 - sp_axis]
    run = 32

    def label(rank, s, t):
        coord = [0, 0]
        coord[sp_axis], coord[1 - sp_axis] = s, t
        return repr(ttnn.FabricNodeId(ttnn.MeshId(rank), coord[0] * layout.mesh[1] + coord[1]))

    for config_id in (0, 1):
        cfg = table.config(config_id)
        assert (cfg.max_sequence_length, cfg.chunk_n_tokens) == (layout.chunk, run)
        for layer, rank in zip(_K31_MLA_ROWS, (0, 1)):  # one MLA layer on each pipeline stage
            for slot in range(cfg.num_slots):
                locs = table.lookup_range(layer, 0, cfg.max_sequence_length, slot, config_id)
                assert len(locs) == cfg.max_sequence_length // run
                for position, loc in zip(range(0, cfg.max_sequence_length, run), locs):
                    offset = position % layout.chunk
                    s = offset // (layout.chunk // sp)
                    t = (offset % (layout.chunk // sp)) // (layout.chunk // (sp * tp))
                    expected = [label(rank, s, t)] if layout.tp_deduped else [label(rank, s, i) for i in range(tp)]
                    chips = [repr(fid) for fid in table.get_device_group(loc.device_group_index).fabric_node_ids]
                    assert sorted(chips) == sorted(expected), (config_id, layer, slot, position, chips)


def _with_distribution_rank(rank):
    return SimpleNamespace(
        tensor_topology=lambda: SimpleNamespace(distribution_shape=lambda: [4] * rank),
    )


def test_full_mesh_gather_of_a_striped_cache_is_refused_with_sp_on_axis_1(expect_error):
    # Striped over every mesh coordinate (rank-2 topology): the row-major label is the stripe order only at
    # sp_axis=0, so a full-mesh gather at sp_axis=1 must raise instead of returning rows out of order.
    striped = _with_distribution_rank(2)
    assert_full_mesh_stripe_order(striped, 0, "test")
    with expect_error(RuntimeError, "needs sp_axis=0, got sp_axis=1"):
        assert_full_mesh_stripe_order(striped, 1, "test")
    # Sharded on one axis (rank-1 topology): no full-mesh ordering to get wrong.
    assert_full_mesh_stripe_order(_with_distribution_rank(1), 1, "test")


@pytest.mark.parametrize(
    "mesh_shape,sp_axis,stored_heads",
    [pytest.param((8, 4), 0, 3, id="8x4-sp0"), pytest.param((4, 4), 0, 6, id="4x4")],
)
def test_kimi_k3_kda_slab_must_match_the_geometry(
    tmp_path, monkeypatch, expect_error, mesh_shape, sp_axis, stored_heads
):
    """The walk strides each slab by the geometry's stored heads (96 / (SP * TP): 3 on 8x4, 6 on 4x4), so a slab sized
    otherwise would publish wrong addresses; the table build refuses it."""
    from models.demos.deepseek_v3_d_p.reference.kimi_k3_config import kimi_k3_kda_config
    from models.demos.deepseek_v3_d_p.tt.kda.state_adapter import KdaContractGeometry

    cache = SimpleNamespace(shape=(1, 1, 32, 32), dtype=ttnn.bfloat8_b, buffer_address=lambda: 0x10000)
    kda_layout = [{"rank": 0, "first_layer": 0, "count": 1, "base_addr": 0x20000}]
    monkeypatch.setattr(kv_chunk_table, "populate_kv_chunk_address_table_block_cyclic", lambda **kwargs: None)
    monkeypatch.setattr(kv_chunk_table, "populate_kv_chunk_address_table_kda", lambda **kwargs: None)
    monkeypatch.setattr(kv_chunk_table, "is_tp_deduped_kv_cache", lambda *_: False)
    monkeypatch.setattr(ttnn, "distributed_context_get_rank", lambda: 0)

    def build(stored_heads):
        geometry = KdaContractGeometry.from_kda_config(
            kimi_k3_kda_config(), mesh_shape=mesh_shape, sp_axis=sp_axis, tp_axis=1 - sp_axis
        )
        # Real ttnn.Shape, as a device slab reports it: it indexes but does not slice.
        slab = SimpleNamespace(shape=ttnn.Shape([1, stored_heads, 128, 128]), buffer_aligned_page_size=lambda: 4096)
        convolution = SimpleNamespace(
            shape=ttnn.Shape([1, 6 * stored_heads, 192]), buffer_aligned_page_size=lambda: 384
        )
        spec = kv_chunk_table.KdaTableSpec(
            geometry=geometry,
            recurrent=slab,
            convolution=convolution,
            recurrent_layout=kda_layout,
            convolution_layout=kda_layout,
            layer_rows=[0],
        )
        return kv_chunk_table._build_and_serialize_merged_kv_chunk_table(
            mesh_device=None,
            caches=[("kvpe", cache), ("kda_recurrent", spec), ("kda_convolution", spec)],
            seq_len=32,
            num_layers=2,
            mesh_shape=mesh_shape,
            sp_axis=sp_axis,
            tp_axis=1 - sp_axis,
            num_users=1,
            path=str(tmp_path / f"k3_{stored_heads}.pb"),
            stage_layouts=[[{"rank": 0, "first_layer": 0, "count": 1, "base_addr": 0x10000}]],
            kvpe_layer_rows=[1],
        )

    # The KDA configs decode agrees on (tt-blaze cache_migration.py), unchanged by storing each head on one chip.
    tensor_type = ttnn.experimental.disaggregation.KvChunkTensorType
    table = ttnn.experimental.disaggregation.import_from_protobuf_file(build(stored_heads=stored_heads))
    assert [table.config_name(i) for i in range(table.num_configs())] == ["00", "01", "02"]
    published = [
        (
            table.config(i).tensor_type,
            table.config(i).max_sequence_length,
            table.config(i).chunk_n_tokens,
            table.config(i).chunk_size_bytes,
        )
        for i in (1, 2)
    ]
    assert published == [(tensor_type.Snapshot, 36_864, 96, 16_384), (tensor_type.Snapshot, 36_864, 64, 384)]
    # A slab holding a TP column's full 24 heads per chip (the pre-sharding size, TP4 on both layouts) is refused.
    with expect_error(
        AssertionError,
        re.escape(f"slab holds (24, 128, 128) per layer but the geometry stores ({stored_heads}, 128, 128)"),
    ):
        build(stored_heads=24)


def test_dflash_latent_forwards_non_default_chunk_size_global(tmp_path, monkeypatch):
    """dflash_latent must forward chunk_size_global (e.g. 2560 on 4x4) to the block-cyclic table walk
    instead of falling back to PREFILL_CHUNK_TOKENS (5120)."""
    kvpe = SimpleNamespace(shape=(1, 1, 1280, 576), dtype=ttnn.bfloat8_b, buffer_address=lambda: 0x10000)
    fnids = [[ttnn.FabricNodeId(ttnn.MeshId(0), r * 4 + c) for c in range(4)] for r in range(4)]
    kvpe_layout = [
        {
            "rank": 0,
            "first_layer": 0,
            "count": 1,
            "base_addr": 0x10000,
            "num_banks": 8,
            "host_tag": 0xABC,
            "fnids": fnids,
        }
    ]
    dflash_layout = [
        {
            "rank": 0,
            "first_layer": 1,
            "count": 2,
            "base_addr": 0x20000,
            "num_banks": 8,
            "host_tag": 0xABC,
            "fnids": fnids,
        }
    ]
    dflash_spec = kv_chunk_table.dflash_mla_spec(
        num_layers=2, latent_dim=576, stage_layout=dflash_layout, tp_deduped=True
    )

    seen_calls = []
    real_populate = kv_chunk_table.populate_kv_chunk_address_table_block_cyclic

    def spy_populate(**kwargs):
        seen_calls.append(kwargs)
        return real_populate(**kwargs)

    monkeypatch.setattr(kv_chunk_table, "populate_kv_chunk_address_table_block_cyclic", spy_populate)
    monkeypatch.setattr(kv_chunk_table, "is_tp_deduped_kv_cache", lambda *_: True)
    monkeypatch.setattr(ttnn, "distributed_context_get_rank", lambda: 0)

    chunk_size_global = 2560
    seq_len = 20_480  # 8 x 2560, bank-aligned for 4x4 TP-deduped
    path = kv_chunk_table._build_and_serialize_merged_kv_chunk_table(
        mesh_device=None,
        caches=[("kvpe", kvpe), ("dflash_latent", dflash_spec)],
        seq_len=seq_len,
        num_layers=1,
        mesh_shape=(4, 4),
        sp_axis=0,
        tp_axis=1,
        num_users=1,
        path=str(tmp_path / "dflash_latent_4x4.pb"),
        stage_layouts=[kvpe_layout],
        chunk_size_global=chunk_size_global,
        dflash_first_layer=1,
    )
    assert len(seen_calls) == 2
    assert all(call["chunk_size_global"] == chunk_size_global for call in seen_calls)
    table = ttnn.experimental.disaggregation.import_from_protobuf_file(path)
    cfg_id = table.config_id_of(kv_chunk_table.DFLASH_LATENT_CONFIG_NAME)
    # On 4x4 (SP=4, TP=4, chunk=2560): chunk_local=640, tp_width=160. Token 640 belongs to SP row 1, col 0 -> chip 4.
    # With the buggy 5120 fallback (chunk_local=1280, tp_width=320), token 640 would have landed on SP row 0, col 2 (chip 2).
    loc = table.lookup(1, 640, 0, cfg_id)
    group = table.get_device_group(loc.device_group_index)
    assert [repr(fid) for fid in group.fabric_node_ids] == [repr(ttnn.FabricNodeId(ttnn.MeshId(0), 4))]


@pytest.mark.parametrize(
    "scaled_fp8_kv_cache, row_bytes",
    [
        # The default (manifest PREFILL_SCALED_FP8_KV_CACHE=1): FP8 latent, scales and bf16 RoPE, 656 B padded to 704.
        pytest.param("1", 704, id="scaled-fp8"),
        # The bf16 row-major fallback (=0): 576 bf16 values. Supported, not validated on device.
        pytest.param("0", 1152, id="bf16-fallback"),
    ],
)
def test_mistral_large_4_table_publishes_72_kv_rows_as_stored(tmp_path, monkeypatch, scaled_fp8_kv_cache, row_bytes):
    """Mistral Large 4's KV table, from the runner's cache-format switch to the
    table its runtime builds over the two 4x4 stages of its manifest's cut: PREFILL_SCALED_FP8_KV_CACHE picks the
    format the runner hands the adapter, the adapter allocates its KVPE cache in it, and config 00 publishes that
    cache as it stores it (scaled FP8: 32 x 704 B rows, the 22,528 B chunk decode's scaled-FP8 cache holds; the bf16
    fallback: 32 x 1152 B, 36,864 B chunks) on 72 rows, one per layer. A KV-sharing consumer is published at its own
    slot, the mirror of layer 35's KV it writes (decode's mirror_shared_kv), on its own stage's chips. Config 01
    publishes index keys on the same layer axis, only at the 44 full indexers (including all nine KV consumers).
    Only the DRAM allocation is faked: a row-major page is its row's bytes padded to Blackhole's 64 B DRAM alignment."""
    from models.demos.common.prefill.adapter import PrefillRunParams, get_adapter
    from models.demos.common.prefill.runners import prefill_runner as runner
    from models.demos.deepseek_v3_d_p.reference.mistral_large_4_config import mistral_large_4_hf_config
    from models.demos.deepseek_v3_d_p.tt.mla.indexer import full_indexer_rank
    from models.demos.deepseek_v3_d_p.tt.runners.adapters import mistral_large_4
    from models.demos.deepseek_v3_d_p.tt.tt_prefill_runtime import TtPrefillRuntime
    from models.demos.deepseek_v3_d_p.utils import kv_cache_utils, kv_sharing

    hf_config = mistral_large_4_hf_config()
    manifest = Path(mistral_large_4.__file__).parents[1] / "manifests" / "mistral_large_4_4x4.json"
    cut, _ = (int(c) for c in json.loads(manifest.read_text())["env"]["PREFILL_PP_LAYER_COUNTS"].split(","))
    stage = SimpleNamespace(mesh=(4, 4), sp_axis=0, chunk=2560)
    monkeypatch.setattr(kv_chunk_table, "is_tp_deduped_kv_cache", lambda *_: True)  # ML4 TP-dedups its caches
    monkeypatch.setattr(ttnn, "distributed_context_get_rank", lambda: 0)

    element_bytes = {ttnn.fp8_e4m3: 1, ttnn.bfloat16: 2, ttnn.bfloat8_b: 1}
    kvpe_base, index_base = 0x1000_0000, 0x2000_0000

    def init_kvpe_cache(*, kvpe_cache_head_dim, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, **_):
        base = index_base if dtype == ttnn.bfloat8_b else kvpe_base  # the indexer-key cache is the only bfp8 one
        return SimpleNamespace(
            shape=(1, 1, 32, kvpe_cache_head_dim),
            dtype=dtype,
            layout=layout,
            buffer_aligned_page_size=lambda: -(-kvpe_cache_head_dim * element_bytes[dtype] // 64) * 64,
            buffer_address=lambda: base,
        )

    monkeypatch.setattr(kv_cache_utils, "init_kvpe_cache", init_kvpe_cache)
    monkeypatch.setenv("PREFILL_SCALED_FP8_KV_CACHE", scaled_fp8_kv_cache)
    adapter = get_adapter("mistral_large_4")
    monkeypatch.setattr(runner, "ADAPTER", adapter)
    params = PrefillRunParams(
        mesh_shape=stage.mesh,
        num_layers=cut,
        first_layer_idx=0,
        is_first_rank=True,
        is_last_rank=False,
        max_seq_len=stage.chunk,
        chunk_size=stage.chunk,
        num_users=1,
        capacity_factor=8,
        num_links=2,
        gate_mode_name="GPT_DEVICE",
        kv_only_last_layer=False,
        weight_cache_path=None,
        sp_axis=stage.sp_axis,
        tp_axis=1 - stage.sp_axis,
        tp_shard_kv=True,
        sparse_kv_cache_format=runner._sparse_kv_cache_format(),
    )
    caches = adapter.allocate_kv_cache(mesh_device=None, hf_config=hf_config, params=params)
    assert caches.kvpe.storage.layout == ttnn.ROW_MAJOR_LAYOUT

    full = [full_indexer_rank(hf_config, layer) for layer in (0, cut, 72)]
    stage_layouts = [
        [_k31_stage(stage, 0, 0, cut, kvpe_base), _k31_stage(stage, 1, cut, 72 - cut, 0x1800_0000)],
        [
            _k31_stage(stage, 0, full[0], full[1] - full[0], index_base),
            _k31_stage(stage, 1, full[1], full[2] - full[1], 0x2800_0000),
        ],
    ]
    runtime = SimpleNamespace(
        mesh_device=None,
        hf_config=hf_config,
        config=SimpleNamespace(
            first_layer_idx=0,
            num_layers=cut,
            max_seq_len=stage.chunk,
            mesh_shape=stage.mesh,
            sp_axis=0,
            tp_axis=1,
            num_users=1,
            cache_num_users=1,
            chunk_size=stage.chunk,
            mtp_levels=0,
            mtp_ack_levels=0,
            is_last_rank=False,
            dflash_enabled=False,
        ),
        kv_table_layer_rows=lambda layouts: TtPrefillRuntime.kv_table_layer_rows(runtime, layouts),
    )
    runtime._dflash_table_args = lambda *a: TtPrefillRuntime._dflash_table_args(runtime, *a)
    runtime._kv_table_args = lambda *a: TtPrefillRuntime._kv_table_args(runtime, *a)
    path = TtPrefillRuntime.build_kv_chunk_table(runtime, caches, str(tmp_path / "ml4.pb"), stage_layouts=stage_layouts)
    table = ttnn.experimental.disaggregation.import_from_protobuf_file(path)

    assert [table.config_name(i) for i in range(table.num_configs())] == ["00", "01"]
    # Full indexers from the checkpoint's text_config.indexer_types, independent of the runtime's reuse predicate.
    index_layers = [
        *range(17),
        *(19, 20, 23, 24, 27, 28, 31, 32),
        *(35, 36, 39, 40, 43, 44, 47, 48, 51, 52, 55, 56, 59, 60, 63, 64, 67, 68, 71),
    ]
    assert full == [0, 25, 44]
    consumers = [layer for layer in range(72) if not kv_sharing.owns_kv(hf_config, layer)]
    assert consumers == [39, 43, 47, 51, 55, 59, 63, 67, 71]

    # One 32-token index-key chunk holds four 32x32 BFP8 tiles.
    for config_id, layers, chunk_bytes in [(0, list(range(72)), 32 * row_bytes), (1, index_layers, 4 * 1088)]:
        cfg = table.config(config_id)
        assert (cfg.num_layers, cfg.chunk_n_tokens, cfg.chunk_size_bytes) == (72, 32, chunk_bytes)
        _, rows = _config_contents(table, config_id)
        populated = [layer for layer in range(72) if any(size for _, size, _ in rows[(layer, 0)])]
        assert set(consumers) <= set(populated)
        assert populated == layers
        published = set()
        for dense, layer in enumerate(layers):
            locs = rows[(layer, 0)]
            assert len(locs) == stage.chunk // 32 and all(size == chunk_bytes for _, size, _ in locs), layer
            rank = int(layer >= cut)
            assert all(
                len(chips) == 1 and chips[0][0].startswith(f"FabricNodeId(M{rank},") for _, _, chips in locs
            ), layer
            locations = {(addr, chips) for addr, _, chips in locs}
            assert len(locations) == len(locs) and not locations & published, (config_id, layer)
            published.update(locations)
            # A swap within a stage preserves both the populated rows and their distinctness. Pin each row's
            # first chunk: 2560 tokens on 16 chips gives five 32-token chunks per chip, striped over eight banks.
            layout = stage_layouts[config_id][rank]
            offset, bank = divmod((dense - layout["first_layer"]) * 5, 8)
            assert locs[0][0] == (bank << 32) | (layout["base_addr"] + offset * chunk_bytes), (config_id, layer)


def _glm54_adapter(monkeypatch, tmp_path):
    """The adapter with the config in the repo, so that no checkpoint is needed."""
    from models.demos.deepseek_v3_d_p.tt.runners.adapters.glm_5_4 import GLM54Adapter

    for key in ("GLM54_HF_MODEL", "PREFILL_HF_MODEL"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("GLM53_HF_MODEL", str(tmp_path))
    return GLM54Adapter()


@pytest.fixture(params=[(1, 0), (4, 0)], ids=["sc1", "sc4"])
def glm54_table(tmp_path, monkeypatch, request):
    from models.demos.common.prefill.runners import prefill_producer
    from models.demos.deepseek_v3_d_p.reference.glm_5_4.schedule import migration_layers
    from models.demos.deepseek_v3_d_p.tt.glm54.runtime import TtGlm54Runtime
    from models.demos.deepseek_v3_d_p.tt.glm54.sliding_window_cache import SlidingWindowCache, SlidingWindowLayout
    from models.demos.deepseek_v3_d_p.tt.mtp_prefill.utils import enable_mtp_indexer_slot
    from models.demos.deepseek_v3_d_p.utils.kv_cache_utils import MlaKvCacheFormat

    ranks, depth = request.param
    computed = int(depth > 0)
    adapter = _glm54_adapter(monkeypatch, tmp_path)
    config = adapter.load_hf_config()
    if computed:
        enable_mtp_indexer_slot(config)
    monkeypatch.setattr(prefill_producer, "MTP_LEVELS", computed)
    monkeypatch.setattr(prefill_producer, "MTP_DECODE_LEVELS", depth)
    layers = migration_layers(config)
    monkeypatch.setattr(prefill_producer, "ADAPTER", adapter)
    monkeypatch.setattr(prefill_producer, "NUM_LAYERS", 106)
    monkeypatch.setattr(kv_chunk_table, "is_tp_deduped_kv_cache", lambda *_: True)
    monkeypatch.setattr(ttnn, "distributed_context_get_rank", lambda: 0)
    layout = SimpleNamespace(mesh=(8, 4))
    split = [(0, 106)] if ranks == 1 else [(0, 26), (26, 28), (54, 28), (82, 24)]
    adapter.validate_migration_placement(split, SimpleNamespace(is_single_host=True), layout.mesh)
    slots = 6 if ranks == 1 else 36
    mesh = SimpleNamespace(shape=layout.mesh, dram_grid_size=lambda: SimpleNamespace(x=8))

    def storage(base, shape):
        return SimpleNamespace(
            shape=shape,
            dtype=ttnn.fp8_e4m3,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            buffer_aligned_page_size=lambda: 704,
            buffer_address=lambda: base,
        )

    # Two 4,096-token chunks give 256 rows per chip, one 32-row stripe per bank.
    gathered = [[], [], []]
    for rank, (first, count) in enumerate(split):
        part = adapter.pipeline_schedule().rank_slice(first, count)
        offset = rank * 0x0100_0000
        window = None
        if 2 in part.loop_passes:
            window = SlidingWindowCache.__new__(SlidingWindowCache)
            window.layout = SlidingWindowLayout(slots, 28, 4096)
            window.saved_kv = storage(0x3000_0000 + offset, (1, 1, slots * 128, 656))
        runtime = object.__new__(TtGlm54Runtime)
        runtime.mesh_device = mesh
        runtime.hf_config = config
        runtime.model = SimpleNamespace(num_layer_passes=count, sliding_window_cache=window)
        runtime.config = SimpleNamespace(
            first_layer_idx=part.first_layer,
            num_layers=part.num_layers,
            is_last_rank=rank == len(split) - 1,
            mtp_levels=computed,
            mtp_ack_levels=depth,
            dflash_enabled=False,
            max_seq_len=8192,
            mesh_shape=layout.mesh,
            sp_axis=0,
            tp_axis=1,
            num_users=slots,
            cache_num_users=slots,
            chunk_size=4096,
        )
        tail = computed if runtime.config.is_last_rank else 0
        nindex = sum(first <= p < first + count for p in layers.index) + tail
        index = (
            SimpleNamespace(
                shape=(slots * nindex, 1, 256, 128),
                dtype=ttnn.bfloat8_b,
                buffer_address=lambda offset=offset: 0x2000_0000 + offset,
            )
            if nindex
            else None
        )
        caches = SimpleNamespace(
            kvpe=SimpleNamespace(
                format=MlaKvCacheFormat.SCALED_FP8,
                storage=storage(0x1000_0000 + offset, (slots * (part.num_layers + tail), 1, 256, 656)),
            ),
            index=index,
        )
        stages = runtime.kv_migration_stages(caches, first, count)
        assert [s.count for s in stages] == [
            sum(first <= p < first + count for p in layers.mla) + tail,
            nindex,
            sum(first <= p < first + count for p in layers.window),
        ]
        for cache, stage in zip(gathered, stages):
            cache.append(_k31_stage(layout, rank, stage.first_layer, stage.count, stage.base_addr))
        if rank == 0:
            root, root_caches = runtime, caches
    path = root.build_kv_chunk_table(
        root_caches, str(tmp_path / "glm54.pb"), num_my_layers=split[0][1], stage_layouts=gathered
    )
    d = ttnn.experimental.disaggregation
    table = d.import_from_protobuf_file(path)
    return table, config, layers, adapter


def test_glm54_106_positions_and_window_snapshot(glm54_table):
    from models.demos.common.prefill.runners.migration_driver import _cache_plan, _layer_runs

    table, config, layers, adapter = glm54_table
    d = ttnn.experimental.disaggregation
    assert layers.mla == (*range(54), *range(82, 106))
    assert layers.window == tuple(range(54, 82))
    assert layers.index == tuple(
        i if i < 54 else i + 28 for i, t in enumerate(config.indexer_types[:78]) if t == "full"
    )
    for idx, ids in enumerate((layers.mla, layers.index, layers.window)):
        assert adapter.cache_layer_rows(idx, 106) == {i: i for i in ids}
    assert [adapter.layer_position_range(i, 5216) for i in (53, 54, 81, 82)] == [
        (0, 5216),
        (0, 128),
        (0, 128),
        (0, 5216),
    ]

    assert _layer_runs(range(106), 5216, adapter.layer_position_range) == [
        (0, 54, 0, 5216),
        (54, 82, 0, 128),
        (82, 106, 0, 5216),
    ]
    plan = _cache_plan(table, None)
    assert [(item["kind"], tuple(item["rows"])) for item in plan] == [
        ("kvpe", layers.mla),
        ("index", layers.index),
        ("window", layers.window),
    ]
    for i, ids in enumerate((layers.mla, layers.index, layers.window)):
        assert table.config_name(i) == f"{i:02d}" and table.config(i).num_layers == 106
        assert tuple(p for p in range(106) if table.lookup(p, 0, 0, i).size_bytes) == ids
    assert table.config(2).tensor_type == d.KvChunkTensorType.Snapshot
    assert table.config(2).max_sequence_length == 128
    assert [table.config(i).chunk_n_tokens for i in range(3)] == [32, 32, 1]
    assert table.config(2).chunk_size_bytes == 704
    assert table.num_position_chunks(2) == 128
    assert len(layers.index) == 21
    slots = table.config(0).num_slots
    assert table.num_configs() == 3
    replicas = table.restore_replicas()
    if slots == 6:
        assert not replicas
    else:
        [(cfg, start, private)] = replicas
        assert (cfg, start, private.num_configs(), private.config().num_layers) == (0, 26, 1, 28)
        for slot in (0, 35):
            for layer in range(28):
                for pos, bank in ((0, 0), (32, 1), (4096, 4)):
                    loc = private.lookup(layer, pos, slot, 0)
                    device = private.get_device_group(loc.device_group_index).fabric_node_ids[0]
                    assert int(device.mesh_id) == 2
                    assert private.get_host(device) == "host-0abc0002"
                    assert loc.noc_addr == (bank << 32) | (0x1200_0000 + (slot * 28 + layer) * 22528)
                    assert loc.noc_addr != table.lookup(start + layer, pos, slot, cfg).noc_addr
    # One stripe in bank 0 per ordinary cache row. Coda offsets restart at zero on G3.
    for cfg, ids, base in [(0, layers.mla, 0x1000_0000), (1, layers.index, 0x2000_0000)]:
        for rank, start, stop in [(0, 0, 106)] if slots == 6 else [(0, 0, 26), (1, 26, 54), (3, 82, 106)]:
            local = [i for i in ids if start <= i < stop]
            for row, layer in enumerate(local):
                for slot in (0, slots - 1):
                    loc = table.lookup(layer, 0, slot, cfg)
                    fid = table.get_device_group(loc.device_group_index).fabric_node_ids[0]
                    assert int(fid.mesh_id) == rank
                    assert (
                        loc.noc_addr
                        == base + rank * 0x0100_0000 + (slot * len(local) + row) * table.config(cfg).chunk_size_bytes
                    )
    rank = 0 if slots == 6 else 2
    for layer in layers.window:
        for slot in (0, slots - 1):
            for pos in range(128):
                loc = table.lookup(layer, pos, slot, 2)
                bank = (slot % 2) * 4 + pos // 32
                assert loc.noc_addr == (bank << 32) | (
                    0x3000_0000 + rank * 0x0100_0000 + (slot // 2 * 32 + pos % 32) * 704
                )
                assert loc.size_bytes == 704
                fid = table.get_device_group(loc.device_group_index).fabric_node_ids[0]
                assert (int(fid.mesh_id), int(fid.chip_id)) == (rank, layer - 54)
                assert table.get_host(fid) == f"host-{0xABC0000+rank:08x}"


@pytest.mark.parametrize("glm54_table", [(1, 4), (4, 7)], indirect=True, ids=["sc1-four", "sc4-seven"])
def test_glm54_mtp_migration(glm54_table, monkeypatch):
    from models.demos.common.prefill.runners import migration_driver, prefill_producer

    table, _, layers, _ = glm54_table
    end = 106 + prefill_producer.MTP_DECODE_LEVELS
    assert [table.config(i).num_layers for i in range(3)] == [end] * 3
    assert [tuple(c["rows"]) for c in migration_driver._cache_plan(table, None)] == [
        (*layers.mla, *range(106, end)),
        (*layers.index, 106),
        layers.window,
    ]
    slot = table.config(0).num_slots - 1
    # The last stage holds 24 coda layers (six full indexers) on SC4, the whole trunk on SC1.
    rank, mla_count, index_count = (3, 25, 7) if slot == 35 else (0, 79, 22)
    for cfg, base, count in [(0, 0x1000_0000, mla_count), (1, 0x2000_0000, index_count)]:
        loc = table.lookup(106, 0, slot, cfg)
        fid = table.get_device_group(loc.device_group_index).fabric_node_ids[0]
        assert int(fid.mesh_id) == rank
        assert loc.noc_addr == base + rank * 0x0100_0000 + ((slot + 1) * count - 1) * table.config(cfg).chunk_size_bytes
    for row in range(106, end):
        assert table.lookup(row, 0, slot, 2).size_bytes == 0
        if row > 106:
            assert table.lookup(row, 0, slot, 1).size_bytes == 0
        for pos in (0, 32, 4096, 8160):
            src = table.lookup(106, pos, slot, 0)
            alias = table.lookup(row, pos, slot, 0)
            assert src.size_bytes > 0
            assert (alias.device_group_index, alias.noc_addr, alias.size_bytes) == (
                src.device_group_index,
                src.noc_addr,
                src.size_bytes,
            )
    assert [(cfg, first, replica.config().num_layers) for cfg, first, replica in table.restore_replicas()] == (
        [(0, 26, 28)] if rank else []
    )

    calls = []
    monkeypatch.delenv("PREFILL_MIGRATION_LAYERS", raising=False)
    driver = migration_driver.MigrationDriver(chunk_size=4096, num_layers=106, default_dst_slot_offset=1)
    driver.client = SimpleNamespace(migrate=lambda **kw: calls.append(kw), wait_complete=lambda *_: None)
    driver._issue([(0, slot, 5216)], kv_table=table)
    assert [(c["layer_start"], c["layer_end_exclusive"], c["pos_end_exclusive"]) for c in calls] == [
        (0, 54, 5216),
        (54, 82, 128),
        (82, end, 5216),
    ]


def test_glm54_verify_migrated_window_and_token_caches(glm54_table, monkeypatch):
    from models.demos.common.prefill.runners.migration_driver import _verify_dst_vs_src_bytes

    table, _, layers, _ = glm54_table
    layer = layers.index[0]
    devices = {(rank, chip): rank * 32 + chip for rank in range(4) for chip in range(32)}
    reads = []
    corrupt = None

    def read(uid, addr, size):
        reads.append((uid, addr, size))
        return bytes([int(addr == corrupt)]) * size

    monkeypatch.setattr(ttnn.experimental.disaggregation, "read_dram_umd", read)

    def verify():
        return _verify_dst_vs_src_bytes(table, devices, [(0, 1, 32)], [layer, 54])

    assert verify()
    assert len(reads) == 2 * (2 + 128)
    for cfg, row, pos in [(0, layer, 0), (1, layer, 0), (2, 54, 127)]:
        corrupt = table.lookup(row, pos, 1, cfg).noc_addr
        assert not verify()
    # On SC4 the third stage's private copy of layer 26 is checked too, by the host that holds it.
    for _, first, copies in table.restore_replicas():
        corrupt = copies.lookup(0, 0, 1, 0).noc_addr
        assert [
            _verify_dst_vs_src_bytes(
                table, {(rank, chip): chip for chip in range(32)}, [(0, 1, 32)], [0, first, 54, 82]
            )
            for rank in range(4)
        ] == [True, True, False, True]


@pytest.mark.parametrize("glm54_table", [(4, 7)], indirect=True, ids=["sc4-seven"])
def test_glm54_source_dump_skips_rows_on_other_hosts(glm54_table, monkeypatch, tmp_path):
    import torch

    from models.demos.common.prefill.runners import migration_driver, prefill_producer

    monkeypatch.setattr(prefill_producer, "_read_device_map", lambda *_: {(0, chip): chip for chip in range(32)})
    monkeypatch.setattr(ttnn.experimental.disaggregation, "read_dram_umd", lambda uid, addr, size: addr)
    monkeypatch.setattr(prefill_producer, "_decode_kv_chunk", lambda addr, dim: torch.zeros(32, dim))
    stats = SimpleNamespace(resident={0: SimpleNamespace(real_len=64)})
    migration_driver._dump_src_kv(str(tmp_path), glm54_table[0], stats, {}, [0, 106])
    rows = torch.load(tmp_path / "src_slot0.pt")["ref_kvpe_list"]
    assert len(rows) == 113
    assert [i for i, row in enumerate(rows) if row is not None] == [0]


def test_glm54_migration_accepts_only_sc1_and_sc4_splits(expect_error, monkeypatch, tmp_path):
    adapter = _glm54_adapter(monkeypatch, tmp_path)
    for split, mesh, single_host in [
        ([(0, 54), (54, 52)], (8, 4), True),
        ([(0, 25), (25, 29), (54, 28), (82, 24)], (8, 4), True),
        ([(0, 106)], (4, 4), True),
        ([(0, 106)], (8, 4), False),
    ]:
        with expect_error(ValueError, "complete SC1 or SC4"):
            adapter.validate_migration_placement(split, SimpleNamespace(is_single_host=single_host), mesh)


def test_glm54_export_refuses_a_misaligned_cache_and_ambiguous_windows(expect_error, monkeypatch, tmp_path):
    from models.demos.deepseek_v3_d_p.tt.glm54.runtime import TtGlm54Runtime
    from models.demos.deepseek_v3_d_p.utils.kv_cache_utils import MlaKvCacheFormat

    runtime = object.__new__(TtGlm54Runtime)
    runtime.config = SimpleNamespace(
        first_layer_idx=0,
        num_layers=78,
        mtp_levels=0,
        dflash_enabled=False,
        max_seq_len=8192,
        mesh_shape=(8, 4),
        num_users=6,
        chunk_size=4096,
    )
    runtime.hf_config = _glm54_adapter(monkeypatch, tmp_path).load_hf_config()
    runtime.mesh_device = SimpleNamespace(dram_grid_size=lambda: SimpleNamespace(x=8))
    saved = SimpleNamespace(dtype=ttnn.fp8_e4m3, buffer_aligned_page_size=lambda: 704)
    runtime.model = SimpleNamespace(
        num_layer_passes=106, sliding_window_cache=SimpleNamespace(saved_kv=saved, layout=runtime._window_layout())
    )
    # 160 rows a chip fill five of the eight DRAM banks, so the next slot would not start at bank 0.
    storage = SimpleNamespace(dtype=ttnn.fp8_e4m3, shape=(78, 1, 160, 656), buffer_aligned_page_size=lambda: 704)
    caches = SimpleNamespace(kvpe=SimpleNamespace(storage=storage, format=MlaKvCacheFormat.SCALED_FP8), index=object())
    with expect_error(ValueError, "DRAM bank 0"):
        runtime.kv_migration_stages(caches, 0, 106)
    owner = dict(first_layer=0, count=28)
    for windows in [[], [owner, owner]]:
        with expect_error(ValueError, "exactly one owner"):
            runtime.build_kv_chunk_table(caches, "unused", stage_layouts=[[], [], windows])


def test_glm54_refuses_the_golden_check(expect_error, monkeypatch, tmp_path):
    """GLM-5.3's golden has one entry per layer, so it cannot check the second pass."""
    from models.demos.common.prefill.runners import prefill_producer

    adapter = _glm54_adapter(monkeypatch, tmp_path)
    monkeypatch.setattr(prefill_producer, "ADAPTER", adapter)
    monkeypatch.setattr(prefill_producer, "PASS_SCHEDULE", adapter.pipeline_schedule())
    with expect_error(ValueError, "dst-bytes"):
        prefill_producer._read_slot_kv_and_check_pcc(None, {}, 0, 32, "unused")


@pytest.mark.parametrize(
    "chips, slot, layer, expected",
    [
        # One entry of 128 rows (four 32-row stripes) per slot on each of 32 chips: slot 1 fills banks 4-7.
        (32, 1, 5, {0: (5, 4, 4096), 31: (5, 4, 4096 + 31 * 704), 32: (5, 5, 4096), 127: (5, 7, 4096 + 31 * 704)}),
        # 16 chips hold 28 layers in two entries per slot: slot 1's layer 20 is chip 4's fourth entry, banks 4-7 of
        # the second stripe row.
        (16, 1, 20, {0: (4, 4, 4096 + 32 * 704), 33: (4, 5, 4096 + 33 * 704), 127: (4, 7, 4096 + 63 * 704)}),
    ],
)
def test_glm54_window_snapshot_sources(chips, slot, layer, expected):
    from models.demos.deepseek_v3_d_p.tt.glm54.sliding_window_cache import SlidingWindowLayout

    layout = SlidingWindowLayout(6, 28, 160 * chips, chips=chips)
    rows = {pos: tuple(rest) for pos, *rest in layout.snapshot_rows(slot, layer, banks=8, address=4096, stride=704)}
    assert sorted(rows) == list(range(128))
    assert {pos: rows[pos] for pos in expected} == expected


def _glm53_with_mtp(monkeypatch, tmp_path, computed, decode):
    """The driver's view of GLM-5.3: 78 layers, then its MTP rows, in an MLA and an index config."""
    from models.demos.common.prefill.adapter import get_adapter
    from models.demos.common.prefill.runners import prefill_producer

    monkeypatch.setenv("GLM53_HF_MODEL", str(tmp_path))
    monkeypatch.setattr(prefill_producer, "ADAPTER", get_adapter("glm_5_3"))
    monkeypatch.setattr(prefill_producer, "NUM_LAYERS", 78)
    monkeypatch.setattr(prefill_producer, "MTP_LEVELS", computed)
    monkeypatch.setattr(prefill_producer, "MTP_DECODE_LEVELS", decode)
    return SimpleNamespace(
        num_configs=lambda: 2,
        config=lambda config_id=0: SimpleNamespace(num_layers=78 + decode),
        config_name=lambda config_id: f"{config_id:02d}",
        lookup=lambda row, pos, slot, config_id: SimpleNamespace(size_bytes=1, noc_addr=row, device_group_index=0),
        get_device_group=lambda index: SimpleNamespace(fabric_node_ids=[]),
    )


@pytest.mark.parametrize("computed, decode", [(0, 0), (1, 7)])
def test_glm53_migration_covers_the_mtp_rows(monkeypatch, tmp_path, computed, decode):
    from models.demos.common.prefill.runners.migration_driver import MigrationDriver, _cache_plan

    table = _glm53_with_mtp(monkeypatch, tmp_path, computed, decode)
    assert [(entry["kind"], list(entry["rows"])) for entry in _cache_plan(table, None)] == [
        ("kvpe", list(range(78 + decode))),
        ("index", list(range(78 + computed))),
    ]
    calls = []
    monkeypatch.delenv("PREFILL_MIGRATION_LAYERS", raising=False)
    driver = MigrationDriver(chunk_size=5120, num_layers=78, default_dst_slot_offset=1)
    driver.client = SimpleNamespace(migrate=lambda **kw: calls.append(kw), wait_complete=lambda *_: None)
    driver._issue([(0, 1, 64)], kv_table=table)
    assert [(call["layer_start"], call["layer_end_exclusive"]) for call in calls] == [(0, 78 + decode)]


@pytest.mark.parametrize("layers, dumped", [(None, range(85)), ([78], [78])], ids=["all", "mtp-only"])
def test_glm53_source_dump_holds_the_mtp_rows(monkeypatch, tmp_path, layers, dumped):
    import torch

    from models.demos.common.prefill.runners import migration_driver, prefill_producer

    table = _glm53_with_mtp(monkeypatch, tmp_path, 1, 7)
    monkeypatch.setattr(prefill_producer, "_read_device_map", lambda *_: {0: 0})
    monkeypatch.setattr(prefill_producer, "_resolve_unique_id", lambda *_: 0)
    monkeypatch.setattr(ttnn.experimental.disaggregation, "read_dram_umd", lambda uid, addr, size: addr)
    monkeypatch.setattr(prefill_producer, "_decode_kv_chunk", lambda row, dim: torch.full((32, dim), float(row)))
    stats = SimpleNamespace(resident={0: SimpleNamespace(real_len=32)})
    migration_driver._dump_src_kv(str(tmp_path), table, stats, {}, layers)
    rows = torch.load(tmp_path / "src_slot0.pt")["ref_kvpe_list"]
    assert len(rows) == 85
    assert {i: row[0, 0, 0, 0].item() for i, row in enumerate(rows) if row is not None} == {i: i for i in dumped}
