# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

"""KV chunk address table builder for the MLA prefill cache.

This is the MODEL-specific half of migration bring-up: build the KvChunkAddressTable
from the device KV layout and serialize it to a protobuf file. ``TtPrefillRuntime``
calls this via ``runtime.build_kv_chunk_table(path)``; the runner then publishes the
serialized table to the migration worker over the generic handshake in
``models.demos.common.prefill.runners.migration`` (the runner owns the comms).

Serialization uses the ttnn binding
``ttnn.experimental.disaggregation.export_to_protobuf_file`` (no separate _migration
extension needed).

NOTE: per-layer LayerAck channel + scheduler-driven migration are NOT here
(owned by the runner / scheduler / worker side).
"""

from dataclasses import dataclass
from typing import Optional

import ttnn
from models.demos.common.prefill.runners.migration import (
    allgather_kv_stage_layout,
    serialize_kv_chunk_table,
    serialize_prebuilt_kv_chunk_table,
)
from models.demos.deepseek_v3_d_p.utils.kv_cache_utils import (
    NUM_CONTIGUOUS_TOKENS_IN_DRAM_BANK,
    create_kv_chunk_address_table_block_cyclic,
    is_tp_deduped_kv_cache,
    kda_chunk_n_tokens,
    kda_segment_bytes,
    kda_window,
    merged_num_layers,
    populate_kv_chunk_address_table_block_cyclic,
    populate_kv_chunk_address_table_dflash,
    populate_kv_chunk_address_table_dflash_snapshot,
    populate_kv_chunk_address_table_kda,
)

# A KV chunk is one DRAM bank's worth of tokens (NUM_CONTIGUOUS_TOKENS_IN_DRAM_BANK=32) x head_dim.
_TILE_DIM = 32
_BFP4_TILE_BYTES = 576  # one 32x32 bfp4 tile: 512 data + 64 exponent bytes
_BFP8_TILE_BYTES = 1088  # one 32x32 bfp8 tile: 1024 data + 64 exponent bytes


def config_name(config_id: int, num_configs: int) -> str:
    """Zero-padded positional config name, matching how blaze's ``kv_chunk_migration_helpers`` names
    the decode table's configs (``width = max(2, len(str(n - 1)))``, at least two digits).

    The KV manager pairs the two tables by config NAME to assign ids, so an unpadded name here makes
    it reject the pair with "KV config '0': name-to-id mismatch across the loaded tables" and exit
    fatally -- decode publishes "00"/"01" while this side published "0"/"1". Sorted names keep ids in
    position order, which the assert below relies on. Same helper as
    ``minimax_m3.tt.runners.kv_chunk_table.config_name`` and
    ``gpt_oss_d_p.tt.runners.kv_chunk_table._stable_config_name``."""
    width = max(2, len(str(max(num_configs - 1, 0))))
    return f"{config_id:0{width}d}"


def dflash_config_name(kind: str, head_idx: int) -> str:
    """Table config name for one global kv-head of the DFlash drafter's K or V context cache.

    ``kind`` is "k" or "v". K names sort ahead of V names, so config-id order is
    k_h00..k_hN-1, v_h00..v_hN-1 — the same K-then-V order the M3 builder documents as the
    src<->dst migration contract."""
    assert kind in ("k", "v"), f"dflash config kind must be 'k' or 'v', got {kind!r}"
    return f"dflash_{kind}_h{head_idx:02d}"


# Table config name of the MLA (DFlash2) drafter's ONE latent cache. MLA has no K/V split and no head axis
# (the 576-wide latent row serves as K and V), so the drafter is a single config. tt-blaze's decode-side
# KvMigrationSpec must publish the SAME name (the KV manager pairs the two tables by name). Sorts after the
# positional "00".."02" configs, so the verifier's ids are unchanged.
DFLASH_LATENT_CONFIG_NAME = "dflash_latent"


def dflash_mla_spec(
    *,
    num_layers: int,
    latent_dim: int,
    stage_layout,
    tp_deduped: bool,
    sliding_window: Optional[int] = None,
) -> dict:
    """The ``dflash_spec`` that routes an MLA drafter into the merged table as :data:`DFLASH_LATENT_CONFIG_NAME`.

    ``stage_layout`` is the drafter latent cache's all-gathered ``KvCacheStage`` layout (only the KV-tail rank
    has ``count > 0``; its ``first_layer`` is where the draft rows start on the global layer axis).
    ``tp_deduped`` is the cache's KV-dedup layout, carried as metadata because the rank building the table
    generally owns no drafter tensor to read it from. When ``sliding_window`` is set (e.g. ``1024``),
    the drafter cache is a replicated ``sliding_window``-token circular ring published as ``Snapshot``."""
    return {
        "kind": "mla",
        "num_layers": int(num_layers),
        "latent_dim": int(latent_dim),
        "stage_layout": stage_layout,
        "tp_deduped": bool(tp_deduped),
        "sliding_window": int(sliding_window) if sliding_window is not None else None,
    }


@dataclass(frozen=True)
class KdaTableSpec:
    """The Kimi-K3 KDA state slabs as the table sees them: the recurrent and convolution configs, named after
    the block-cyclic caches -- "01"/"02" for K3 (kvpe only), "02"/"03" for K3.1 (kvpe + DSA index).

    ``geometry`` fixes the segment numbering, the device groups and the slab strides; ``recurrent`` / ``convolution`` are this rank's slabs when it
    holds any (None on a rank that builds the table for KDA layers it does not own); the two layouts are
    the all-gathered ``KvCacheStage`` layouts in compacted KDA-slot space; ``layer_rows`` maps that
    space to model layers. See ``populate_kv_chunk_address_table_kda``.
    """

    geometry: object
    recurrent: Optional[ttnn.Tensor]
    convolution: Optional[ttnn.Tensor]
    recurrent_layout: list
    convolution_layout: list
    layer_rows: list

    def tensor(self, kind: str):
        return self.recurrent if kind == "kda_recurrent" else self.convolution

    def layout(self, kind: str):
        return self.recurrent_layout if kind == "kda_recurrent" else self.convolution_layout


KDA_TABLE_KINDS = ("kda_recurrent", "kda_convolution")


def _dram_chunk_size_bytes(cache) -> int:
    """Bytes of one 32-token DRAM-bank chunk ([.., 32, head_dim]) of `cache`, from its dtype:
      * block-float (TILE): head_dim / 32 tiles, each 1088 bytes for BFP8 or 576 bytes for BFP4.
      * bfloat16/fp8_e4m3 (ROW_MAJOR): 32 native row pages, including any DRAM page alignment.
    Derived from the tensor so dense tiled-bfp8 KVPE, sparse BF16 or packed scaled-FP8 KVPE, and the
    tiled index cache each size themselves from their physical representation."""
    head_dim = cache.shape[-1]
    if cache.dtype in (ttnn.bfloat8_b, ttnn.bfloat4_b):
        # Block-float is tiled 32x32, so head_dim must be a whole number of tiles — otherwise integer division
        # would silently undersize the chunk and corrupt the address table.
        if head_dim % _TILE_DIM != 0:
            raise ValueError(f"{cache.dtype} KV cache head_dim {head_dim} must be a multiple of {_TILE_DIM} (tiled)")
        tile_bytes = _BFP4_TILE_BYTES if cache.dtype == ttnn.bfloat4_b else _BFP8_TILE_BYTES
        return (head_dim // _TILE_DIM) * tile_bytes
    if cache.dtype in (ttnn.bfloat16, ttnn.fp8_e4m3):
        # Each token is one native row-major buffer page. Use its physical aligned size rather than
        # head_dim * element_size: the migration worker copies raw DRAM bytes and must include padding.
        if cache.layout != ttnn.ROW_MAJOR_LAYOUT:
            raise ValueError(
                f"{cache.dtype} KV cache must be ROW_MAJOR for contiguous chunk sizing, got {cache.layout}"
            )
        return NUM_CONTIGUOUS_TOKENS_IN_DRAM_BANK * cache.buffer_aligned_page_size()
    raise ValueError(f"unsupported KV cache dtype for chunk sizing: {cache.dtype}")


def _num_layers_from_cache(cache, num_users: int) -> int:
    """Layer count a KV cache holds, recovered from its folded batch dim. init_kvpe_cache lays caches
    out user-major with shape[0] = num_users * num_layers, so dividing the batch dim by num_users gives
    this cache's layer count — all layers for the KVPE cache, full-layers-only for the GLM-5.3 index
    cache (which allocate_kv_cache sizes to num_full)."""
    return cache.shape[0] // num_users


def build_and_serialize_kv_chunk_table(
    *,
    mesh_device,
    kvpe_cache,
    seq_len,
    num_layers,
    mesh_shape,
    sp_axis,
    num_users,
    chunk_size_global,
    path,
    cache_num_users=None,
    index_kv_cache=None,
    dflash_caches=None,
    dflash_spec=None,
    dflash_first_layer=0,
    tp_axis,
    first_layer_idx=0,
    num_my_layers=None,
    stage_layouts=None,
    layer_rows=None,
    index_layer_ids=None,
    kda=None,
    kvpe_alias_rows=None,
    window_snapshot=None,
    kvpe_restore_stage=None,
) -> str:
    """Build the MLA block-cyclic KV chunk address table and serialize it to ``path`` for the
    inference server's SET_TABLE. Returns the path on success.

    ``kvpe_alias_rows`` (``{alias row: source row}``): config-0 rows published at another row's
    addresses, for decode MTP levels that share one KV cache. Merged (DSA) table only.

    ``kda`` (Kimi-K3/K3.1): a :class:`KdaTableSpec` describing the KDA state slabs. It adds the recurrent and
    convolution configs after the block-cyclic ones -- "01"/"02" after kvpe alone (K3), "02"/"03" after kvpe
    and the DSA index cache (K3.1) -- on the contract's synthetic position axis
    (strides 96 / 64 over one window, see ``kda_position``), tagged Snapshot, and published on the
    model's layer axis via its own ``layer_rows``; ``layer_rows`` (the kvpe map) is honoured on the merged
    path as well.

    Chunked prefill stores KV positions block-cyclic across the SP shards, so the table maps each
    natural position to its true storage chip + offset. The migration worker copies the chunks the
    table lists for the migrated range. A contiguous (wrong) table still works for a blanket copy of
    the WHOLE cache, but any sub-cache migration (a [0, N) prefix, or a prompt shorter than
    max_seq_len) lists the wrong, block-cyclically-scattered chunks and fails its PCC check.

    ``chunk_size_global`` is the block-cyclic period: the prefill chunk size the caches were written
    with (5120 on 8x4 stages, 2560 on 4x4). Every block-cyclic config here is laid out with it.

    ``index_kv_cache`` (sparse/DSA models only): when given, a single MERGED table describes BOTH
    caches — config 0 = the KVPE cache, config 1 = the index-key cache — sharing one device-group
    side table. None (dense models) → the usual single-config table over the KVPE cache alone.

    ``window_snapshot`` adds GLM-5.4's saved window as config 02. Pass the window layout,
    pass positions and gathered owner. The MLA and index row maps use that same pass-position axis.

    ``dflash_spec`` with ``kind == "mla"`` (:func:`dflash_mla_spec`): the MLA (DFlash2) drafter's single latent
    cache, published as ONE block-cyclic config named :data:`DFLASH_LATENT_CONFIG_NAME` on rows
    ``dflash_first_layer ..`` of the global layer axis, through the verifier's own block-cyclic walk (so it
    honours the same KV-dedup layout). Used on single- and multi-rank paths alike.

    ``dflash_spec`` (GQA DFlash drafter under pipeline parallelism): the same drafter configs as
    ``dflash_caches`` below, but described without a local tensor — ``{num_kv_heads, head_dim,
    num_layers, k_stage_layout, v_stage_layout}``. Use it when the rank building the table is not the
    rank that owns the drafter caches (the KV tail), which is every multi-rank run. Geometry comes from
    the drafter checkpoint config (loaded on every rank), the two stage layouts from
    ``allgather_kv_stage_layout``. Mutually exclusive with ``dflash_caches``.

    ``dflash_caches`` (DFlash drafter only): ``(k_cache, v_cache)`` for the drafter's context-KV, which
    also joins the merged table — ``2 * num_kv_heads`` further configs, named by
    :func:`dflash_config_name`, because the table key is (layer, position, slot) with no head axis. The
    drafter's shapes carry everything else: layer count from ``shape[0] // num_users`` (user-major fold),
    ``num_kv_heads`` from ``shape[1] * tp`` (dim 1 is this chip's TP head slice), head_dim from
    ``shape[-1]``. Passing these turns even a DENSE model's table into a merged one.

    ``dflash_first_layer``: where the drafter's layers sit on the table's GLOBAL layer axis (the
    verifier's layer count, since the drafter runs after every verifier layer). Layer ids mean the same
    thing in every config here — config 1 is widened the same way below — so the drafter's 6 layers are
    published as ``dflash_first_layer ..  +5`` rather than as their own 0..5.

    ``first_layer_idx`` / ``num_my_layers`` / ``stage_layouts`` (pipeline-parallel only): this rank owns
    layers [first_layer_idx, first_layer_idx + num_my_layers); ``stage_layouts`` holds ONE all-gathered
    per-stage layout per block-cyclic cache (config order), so rank 0 builds one table spanning every
    stage while the collectives ran on all ranks. Leave it None to gather inline (single-rank / tests).

    ``cache_num_users``: slots the caches are allocated with, when more than the ``num_users`` the table
    publishes. A traced packed forward adds a scratch slot after them (``kv_cache_slots``); it only changes
    the layer count derived from a cache's folded batch dim. Defaults to ``num_users``.

    KV dedup is read from the KVPE cache's declared topology (is_tp_deduped_kv_cache), so the table cannot
    disagree with the allocation. ``tp_axis`` is the dflash head-count geometry, not the dedup switch."""

    if kvpe_restore_stage is not None and window_snapshot is None:
        raise ValueError("Private pass-1 KV requires the pass-2 window owner")
    if window_snapshot is not None and (
        index_kv_cache is None
        or layer_rows is None
        or index_layer_ids is None
        or kvpe_alias_rows is not None
        or kda is not None
        or dflash_caches is not None
        or dflash_spec is not None
    ):
        raise ValueError("The GLM-5.4 window requires exactly the MLA and index caches with pass-position maps")
    primary_cache = kvpe_cache.storage
    # One tagged list of every cache this rank owns, merged into ONE table downstream. The tag routes
    # each cache to its populate path: "kvpe" / "index" are block-cyclic MLA caches named positionally
    # (KVPE at config 0, index at 1); "dflash" is the drafter's (k, v) pair that fans out per-head.
    all_caches = [("kvpe", primary_cache)]
    if index_kv_cache is not None:
        all_caches.append(("index", index_kv_cache))
    if dflash_caches is not None:
        all_caches.append(("dflash", dflash_caches))
    if dflash_spec is not None:
        assert dflash_caches is None, "pass the drafter either as local tensors or as a staged spec, not both"
        all_caches.append(("dflash_latent" if dflash_spec.get("kind") == "mla" else "dflash_staged", dflash_spec))
    if kda is not None:
        all_caches.extend((kind, kda) for kind in KDA_TABLE_KINDS)
    if index_kv_cache is not None or dflash_caches is not None or dflash_spec is not None or kda is not None:
        return _build_and_serialize_merged_kv_chunk_table(
            mesh_device=mesh_device,
            caches=all_caches,
            seq_len=seq_len,
            num_layers=num_layers,
            mesh_shape=mesh_shape,
            sp_axis=sp_axis,
            tp_axis=tp_axis,
            num_users=num_users,
            chunk_size_global=chunk_size_global,
            path=path,
            cache_num_users=cache_num_users,
            stage_layouts=stage_layouts,
            index_layer_ids=index_layer_ids,
            dflash_first_layer=dflash_first_layer,
            kvpe_layer_rows=layer_rows,
            kvpe_alias_rows=kvpe_alias_rows,
            window_snapshot=window_snapshot,
            kvpe_restore_stage=kvpe_restore_stage,
        )
    assert kvpe_alias_rows is None, "kvpe_alias_rows is wired into the merged (DSA) table only"

    # Single config: the KVPE cache is the only one described, so its layout is the only one gathered.
    stage_layout = stage_layouts[0] if stage_layouts else None
    kv_dedup = is_tp_deduped_kv_cache(primary_cache, mesh_shape)

    def _builder(*, config, chunk_size_bytes, num_users):
        return create_kv_chunk_address_table_block_cyclic(
            config=config,
            mesh_device=mesh_device,
            mesh_shape=mesh_shape,
            seq_len=seq_len,
            sp_axis=sp_axis,
            kvpe_cache=primary_cache,
            chunk_size_bytes=chunk_size_bytes,
            num_users=num_users,
            first_layer_idx=first_layer_idx,
            num_my_layers=num_my_layers,
            stage_layout=stage_layout,
            layer_rows=layer_rows,
            tp_axis=tp_axis if kv_dedup else None,
            chunk_size_global=chunk_size_global,
            cache_num_users=cache_num_users,
        )

    return serialize_kv_chunk_table(
        table_builder=_builder,
        num_layers=num_layers,
        max_seq_len=seq_len,
        num_users=num_users,
        chunk_n_tokens=NUM_CONTIGUOUS_TOKENS_IN_DRAM_BANK,
        chunk_size_bytes=_dram_chunk_size_bytes(primary_cache),
        path=path,
    )


def _build_and_serialize_merged_kv_chunk_table(
    *,
    mesh_device,
    caches,
    seq_len,
    num_layers,
    mesh_shape,
    sp_axis,
    num_users,
    path,
    tp_axis,
    chunk_size_global=None,
    cache_num_users=None,
    stage_layouts=None,
    index_layer_ids=None,
    dflash_first_layer=0,
    kvpe_layer_rows=None,
    kvpe_alias_rows=None,
    window_snapshot=None,
    kvpe_restore_stage=None,
) -> str:
    """Build ONE KvChunkAddressTable over every cache this rank owns and serialize it to ``path``.
    ``caches`` is a tagged list of ``(kind, payload)``: ``("kvpe", tensor)`` / ``("index", tensor)`` for
    the block-cyclic MLA caches, named "00" (KVPE), "01" (GLM-5.3 index); ``("dflash", (k_cache, v_cache))``
    for the DFlash drafter (Kimi-only), which adds one config per (K|V, kv-head) via
    :func:`dflash_config_name`. Names must stay in sorted order (asserted) so the protobuf round-trip
    keeps KVPE at config id 0 and the index at 1 — see the naming note at the top of this module.

    ``index_layer_ids``: dense row -> global layer map; publishes config 1 on the LAYER axis so one
    layer number selects the same layer in every config. None keeps the compacted axis.

    ``kvpe_layer_rows``: the same map for config 0, for a HYBRID attention stack whose kvpe stage is
    numbered in compacted MLA-slot space (Kimi-K3). Without it a merged table would publish kvpe rows
    at slot numbers while the single-config path publishes them at layers. With it, config 0 spans the
    KDA layers too, including trailing ones that hold no KV. Required when a KDA layer lies past config 0's
    own rows.

    ``kvpe_alias_rows``: ``{alias row: source row}`` past config 0's layers, each published at its source's
    addresses; a source must hold KV. Config 0 widens to cover them; config 1 widens with it (one layer axis)
    but gets no aliases.

    ``("kda_recurrent", spec)`` / ``("kda_convolution", spec)`` (Kimi-K3/K3.1): a :class:`KdaTableSpec`; these
    take the decimal names after the block-cyclic caches (00 kvpe / 01 index / 02 recurrent / 03 convolution
    when all are present) and are populated by
    ``populate_kv_chunk_address_table_kda`` from the layouts the spec carries.

    ``stage_layouts`` is one all-gathered layout per block-cyclic cache, in the same order — each config
    needs its own, since a layout carries one cache's DRAM base and one layer-index space. Only rank 0
    reaches this function, so the gather cannot happen here; None gathers inline, correct only
    single-rank."""
    disagg = ttnn.experimental.disaggregation

    # (name, cache, head_idx); head_idx is None for the block-cyclic MLA caches ("kvpe" / "index"), the
    # global kv-head otherwise ("dflash" drafter). Block-cyclic entries come first so config names sort
    # globally (asserted below) with KVPE at id 0.
    entries = []
    dflash_kv_heads = 0
    n_block_cyclic = 0
    # Known up front so config_name() can pad to a stable width: the block-cyclic caches and the KDA
    # state slabs are the positionally-named configs, and their count fixes the width for all of them.
    n_positional = sum(1 for kind, _ in caches if kind in ("kvpe", "index") or kind in KDA_TABLE_KINDS)
    kvpe_config_name = config_name(0, n_positional)
    index_config_name = None
    # Drafter-only, pipeline-parallel path: config name -> its all-gathered stage layout, and the
    # geometry that replaces the tensor a non-owning rank does not have. Empty on the single-stage path.
    dflash_stage_of = {}
    dflash_staged = None
    # Kimi-K3 KDA state slabs: config name -> (kind, KdaTableSpec). Named after the block-cyclic caches
    # so kvpe keeps id 0; on the synthetic KDA axis, so they never enter the block-cyclic bookkeeping below.
    kda_configs = {}
    # MLA drafter latent cache (dflash_mla_spec): block-cyclic like kvpe, but described by its gathered layout
    # alone (the table-building rank generally does not own it), so it is kept out of `entries`.
    dflash_latent = None
    for kind, payload in caches:
        if kind in ("kvpe", "index"):  # block-cyclic MLA caches -> populate_kv_chunk_address_table_block_cyclic
            if kind == "index":
                index_config_name = config_name(n_block_cyclic, n_positional)
            entries.append((config_name(n_block_cyclic, n_positional), payload, None))
            n_block_cyclic += 1
        elif kind in KDA_TABLE_KINDS:
            kda_configs[config_name(n_block_cyclic + len(kda_configs), n_positional)] = (kind, payload)
        elif kind == "dflash_latent":
            assert dflash_latent is None, "at most one MLA drafter latent cache per table"
            if payload["latent_dim"] % _TILE_DIM != 0:
                raise ValueError(f"drafter latent_dim {payload['latent_dim']} must be a multiple of {_TILE_DIM}")
            dflash_latent = payload
        elif kind == "dflash_staged":
            # Pipeline-parallel drafter: rank 0 builds the table but owns no drafter tensor, so the
            # entries are described entirely by gathered metadata + the drafter config every rank loads.
            # Geometry needs no all-gather (DFlashDrafterConfig is checkpoint-wide); only the addresses do.
            dflash_kv_heads = payload["num_kv_heads"]
            if payload["head_dim"] % _TILE_DIM != 0:
                # Guard the division below: integer division would silently undersize every chunk and
                # point the whole drafter half of the table at the wrong bytes.
                raise ValueError(f"drafter head_dim {payload['head_dim']} must be a multiple of {_TILE_DIM} (tiled)")
            dflash_staged = {
                "num_layers": payload["num_layers"],
                "chunk_size_bytes": (payload["head_dim"] // _TILE_DIM) * _BFP8_TILE_BYTES,
            }
            for k_or_v, layout in (("k", payload["k_stage_layout"]), ("v", payload["v_stage_layout"])):
                for h in range(dflash_kv_heads):
                    name = dflash_config_name(k_or_v, h)
                    entries.append((name, None, h))
                    dflash_stage_of[name] = layout
        elif kind == "dflash":
            k_cache, v_cache = payload
            # Distinct allocations, else every V config aliases K's addresses (a same-address table
            # still looks well-formed). dim 1 is this chip's TP head slice, so the GLOBAL head count is
            # shape[1]*tp.
            assert (
                k_cache.buffer_address() != v_cache.buffer_address()
            ), "drafter K and V must be distinct allocations (same buffer => V configs alias K)"
            assert v_cache.shape == k_cache.shape, f"drafter V shape {v_cache.shape} != K shape {k_cache.shape}"
            dflash_kv_heads = k_cache.shape[1] * mesh_shape[tp_axis]
            entries += [
                (dflash_config_name(k_or_v, h), cache, h)
                for k_or_v, cache in (("k", k_cache), ("v", v_cache))
                for h in range(dflash_kv_heads)
            ]
        else:
            raise ValueError(
                f"unknown KV table cache kind: {kind!r} (expected 'kvpe', 'index', 'dflash', 'dflash_staged', "
                f"'dflash_latent', 'kda_recurrent' or 'kda_convolution')"
            )

    block_cyclic = [(name, cache) for name, cache, head_idx in entries if head_idx is None]
    # The KVPE cache (config 0) decides the layout; every block-cyclic cache must share it.
    kv_dedup = is_tp_deduped_kv_cache(block_cyclic[0][1], mesh_shape)
    for name, cache in block_cyclic:
        assert is_tp_deduped_kv_cache(cache, mesh_shape) == kv_dedup, (
            f"KV table config {name!r} is {'not ' if kv_dedup else ''}TP-deduped but the KVPE cache "
            f"{'is' if kv_dedup else 'is not'}; every block-cyclic cache must share one layout"
        )
    if stage_layouts is None:
        stage_layouts = [
            allgather_kv_stage_layout(
                mesh_device,
                int(cache.buffer_address()),
                mesh_shape,
                first_layer_idx=0,
                num_my_layers=_num_layers_from_cache(cache, cache_num_users or num_users),
            )
            for _, cache in block_cyclic
        ]
    if len(stage_layouts) != len(block_cyclic):
        raise RuntimeError(
            f"merged table has {len(block_cyclic)} block-cyclic caches but got {len(stage_layouts)} gathered "
            "stage layouts; the runtime must describe every config it merges (one KvCacheStage per cache, "
            "in config order)."
        )
    layout_of = {name: layout for (name, _), layout in zip(block_cyclic, stage_layouts)}

    # int(): the binding hands back a strong Rank type, which never compares equal to the plain int
    # the gathered stages are keyed by.
    my_rank = int(ttnn.distributed_context_get_rank())

    def _table_config(cache, stage_layout):
        cfg = disagg.KvChunkAddressTableConfig()
        if cache is None:
            # Staged drafter config: no local tensor to size from. The drafter is not layer-partitioned,
            # so its depth is the drafter's own rather than a sum over stages, and its chunk size follows
            # from head_dim (the cache is always bfp8/TILE -- allocate_dflash_kv_cache). The axis is
            # published from 0 so a global layer id indexes it directly; only the tail rows are filled.
            cfg.num_layers = dflash_first_layer + dflash_staged["num_layers"]
            cfg.max_sequence_length = seq_len
            cfg.num_slots = num_users
            cfg.chunk_n_tokens = NUM_CONTIGUOUS_TOKENS_IN_DRAM_BANK
            cfg.chunk_size_bytes = dflash_staged["chunk_size_bytes"]
            return cfg
        if stage_layout is None:
            # Drafter cache: single-stage, so its depth comes off the cache itself (the 6 draft layers,
            # user-major shape[0] // num_users), then offset onto the global axis as above.
            cfg.num_layers = dflash_first_layer + _num_layers_from_cache(cache, num_users)
        else:
            # Match a layout to its cache by DRAM base, so a runtime returning its stages out of config
            # order is caught here instead of silently addressing one cache with the other's layout.
            base_addr = int(cache.buffer_address())
            if not any(s["rank"] == my_rank and s["base_addr"] == base_addr for s in stage_layout):
                raise RuntimeError(
                    f"gathered stage layout does not describe this cache: rank {my_rank} has no stage at "
                    f"{hex(base_addr)} in {[(s['rank'], hex(s['base_addr'])) for s in stage_layout]} — "
                    "stages are out of config order."
                )
            # Size the config to the GLOBAL layer total, summed over the gathered stages: the KVPE cache's
            # every layer, and the index cache's full-indexer layers only (GLM-5.3 cross-layer reuse — the
            # shared layers own no indexer slot; dense has one per layer, so it equals num_layers).
            cfg.num_layers = merged_num_layers(stage_layout)
        cfg.max_sequence_length = seq_len
        cfg.num_slots = num_users
        cfg.chunk_n_tokens = NUM_CONTIGUOUS_TOKENS_IN_DRAM_BANK
        cfg.chunk_size_bytes = _dram_chunk_size_bytes(cache)
        return cfg

    block_cyclic_names = [name for name, _, head_idx in entries if head_idx is None]
    other_names = [name for name, _, head_idx in entries if head_idx is not None]
    latent_names = [DFLASH_LATENT_CONFIG_NAME] if dflash_latent is not None else []
    names = block_cyclic_names + list(kda_configs) + other_names + latent_names
    assert names == sorted(names), f"config names must already be sorted (protobuf renumbers by name): {names}"
    configs = {name: _table_config(cache, layout_of.get(name)) for name, cache, _ in entries}

    # A hybrid stack's kvpe stage is numbered in compacted slab space; publish config 0 on the layer axis
    # (the extent grows, the DRAM rows the gathered layout addresses do not). The extent covers the KDA rows
    # too, since a stack may end in KDA layers; the KDA configs and a layer-mapped index config take it below.
    if kvpe_layer_rows is not None:
        dense_rows = configs[kvpe_config_name].num_layers
        assert (
            len(kvpe_layer_rows) == dense_rows
        ), f"kvpe_layer_rows has {len(kvpe_layer_rows)} entries but config 0 spans {dense_rows} compacted slabs"
        kda_rows = [row for _, spec in kda_configs.values() for row in spec.layer_rows]
        configs[kvpe_config_name].num_layers = max(dense_rows, max([*kvpe_layer_rows, *kda_rows]) + 1)

    # Checked before the alias rows extend config 0, so an alias cannot stand in for a KDA layer.
    model_layers = configs[kvpe_config_name].num_layers
    for kind, spec in kda_configs.values():
        assert max(spec.layer_rows) < model_layers, (
            f"{kind} reaches layer {max(spec.layer_rows)} but config 0 spans {model_layers} layers; "
            "a hybrid stack must pass kvpe_layer_rows"
        )

    if kvpe_alias_rows:
        kv_rows = range(model_layers) if kvpe_layer_rows is None else kvpe_layer_rows
        assert min(kvpe_alias_rows) >= model_layers and set(kvpe_alias_rows.values()) <= set(kv_rows), (
            f"kvpe_alias_rows {kvpe_alias_rows} must add rows past config 0's {model_layers} layers "
            "and point at layers that hold KV"
        )
        configs[kvpe_config_name].num_layers = max(kvpe_alias_rows) + 1

    for name, (kind, spec) in kda_configs.items():
        cfg = disagg.KvChunkAddressTableConfig()
        cfg.num_layers = configs[kvpe_config_name].num_layers
        cfg.max_sequence_length = kda_window(spec.geometry)
        cfg.num_slots = num_users
        cfg.chunk_n_tokens = kda_chunk_n_tokens(spec.geometry, kind)
        cfg.chunk_size_bytes = kda_segment_bytes(spec.geometry, kind)
        cfg.tensor_type = disagg.KvChunkTensorType.Snapshot
        tensor = spec.tensor(kind)
        if tensor is not None:
            # The walk strides the slab by the geometry's stored heads; a slab sized otherwise would be
            # published at the wrong addresses.
            stored = (
                spec.geometry.stored_recurrent_shape
                if kind == "kda_recurrent"
                else spec.geometry.stored_convolution_shape
            )
            per_layer = tuple(tensor.shape)[1:]  # a ttnn.Shape does not slice
            assert per_layer == tuple(
                stored[1:]
            ), f"{kind} slab holds {per_layer} per layer but the geometry stores {tuple(stored[1:])}"
            page = tensor.buffer_aligned_page_size()
            assert (
                cfg.chunk_size_bytes % page == 0
            ), f"{kind} slab page {page} bytes does not tile a {cfg.chunk_size_bytes}-byte segment"
        total = sum(stage["count"] for stage in spec.layout(kind))
        assert total == len(
            spec.layer_rows
        ), f"{kind} stages span {total} compacted layers but layer_rows has {len(spec.layer_rows)} entries"
        configs[name] = cfg

    if dflash_latent is not None:
        # Same axis rule as the GQA drafter: published from 0 so a global layer id indexes it, draft rows at
        # dflash_first_layer.. (the gathered stage's first_layer, which _dflash_table_args reads it from).
        owning = [stage for stage in dflash_latent["stage_layout"] if stage["count"] > 0]
        if len(owning) != 1 or owning[0]["count"] != dflash_latent["num_layers"]:
            raise RuntimeError(
                f"the MLA drafter is built on exactly one rank with all {dflash_latent['num_layers']} draft layers; "
                f"gathered stages {[(s['rank'], s['first_layer'], s['count']) for s in dflash_latent['stage_layout']]}"
            )
        if owning[0]["first_layer"] != dflash_first_layer:
            raise RuntimeError(
                f"drafter latent stage starts at layer {owning[0]['first_layer']} but the table places the draft "
                f"rows at {dflash_first_layer}"
            )
        sliding_window = dflash_latent.get("sliding_window")
        if sliding_window is None and dflash_latent["tp_deduped"] != kv_dedup:
            # One device-group layout per table: populate_kv_chunk_address_table_block_cyclic registers groups
            # per (row[, col]); mixing layouts would be expressible, but nothing reads it that way today.
            raise RuntimeError(
                f"drafter latent cache tp_deduped={dflash_latent['tp_deduped']} but the KVPE cache is "
                f"{'' if kv_dedup else 'not '}TP-deduped; allocate the drafter with the verifier's tp_shard_kv"
            )
        cfg = disagg.KvChunkAddressTableConfig()
        cfg.num_layers = dflash_first_layer + dflash_latent["num_layers"]
        cfg.max_sequence_length = sliding_window if sliding_window is not None else seq_len
        cfg.num_slots = num_users
        cfg.chunk_n_tokens = NUM_CONTIGUOUS_TOKENS_IN_DRAM_BANK
        cfg.chunk_size_bytes = (dflash_latent["latent_dim"] // _TILE_DIM) * _BFP8_TILE_BYTES  # always bf8/TILE
        if sliding_window is not None:
            cfg.tensor_type = disagg.KvChunkTensorType.Snapshot
        configs[DFLASH_LATENT_CONFIG_NAME] = cfg

    # Widen the index config to the layer axis before the table is built (extents are fixed at construction).
    # The compacted extent stays the DRAM row count: only the published axis grows, so the stage layouts
    # gathered above (dense, one per cache) keep addressing the same rows.
    if index_config_name is not None and index_layer_ids is not None:
        index_dense_layers = configs[index_config_name].num_layers
        # Global layer total: under PP the `num_layers` arg is this rank's slice, config 0 spans every stage.
        global_layers = configs[kvpe_config_name].num_layers
        assert len(index_layer_ids) == index_dense_layers, (
            f"index_layer_ids has {len(index_layer_ids)} entries but the index config spans "
            f"{index_dense_layers} compacted layers; every dense row needs a global layer id"
        )
        assert (
            max(index_layer_ids) < global_layers
        ), f"index_layer_ids reaches layer {max(index_layer_ids)} but the table spans {global_layers} layers"
        configs[index_config_name].num_layers = global_layers
    if window_snapshot is not None:
        window, window_ids, window_stage = window_snapshot
        window_name = config_name(len(configs), len(configs) + 1)
        cfg = disagg.KvChunkAddressTableConfig()
        cfg.num_layers = configs[kvpe_config_name].num_layers
        cfg.num_slots = num_users
        cfg.max_sequence_length = window.window
        # Each saved token is one snapshot entry, including the DRAM page alignment.
        cfg.chunk_n_tokens = 1
        # Saved rows use the same scaled FP8 allocation as MLA, checked on the window owner.
        cfg.chunk_size_bytes = configs[kvpe_config_name].chunk_size_bytes // NUM_CONTIGUOUS_TOKENS_IN_DRAM_BANK
        cfg.tensor_type = disagg.KvChunkTensorType.Snapshot
        configs[window_name] = cfg
    table = disagg.KvChunkAddressTable(configs)

    for name, cache, head_idx in entries:
        cfg, config_id = configs[name], table.config_id_of(name)
        if head_idx is None:  # MLA/kimi block-cyclic model cache
            # Every block-cyclic cache shares the dedup layout, so all such configs resolve to the same
            # device groups (add_device_group dedups, so they are registered once and shared).
            populate_kv_chunk_address_table_block_cyclic(
                lookup_table=table,
                config=cfg,
                mesh_device=mesh_device,
                mesh_shape=mesh_shape,
                seq_len=seq_len,
                sp_axis=sp_axis,
                tt_kvpe_cache=cache,
                chunk_size_bytes=cfg.chunk_size_bytes,
                num_users=num_users,
                config_id=config_id,
                stage_layout=layout_of[name],
                layer_rows=(
                    index_layer_ids
                    if name == index_config_name
                    else (kvpe_layer_rows if name == kvpe_config_name else None)
                ),
                tp_axis=tp_axis if kv_dedup else None,
                alias_rows=kvpe_alias_rows if name == kvpe_config_name else None,
                chunk_size_global=chunk_size_global,
            )
        else:  # one global kv-head of the drafter's K or V cache
            populate_kv_chunk_address_table_dflash(
                lookup_table=table,
                config=cfg,
                mesh_device=mesh_device,
                mesh_shape=mesh_shape,
                seq_len=seq_len,
                sp_axis=sp_axis,
                tp_axis=tp_axis,
                kv_cache=cache,
                chunk_size_bytes=cfg.chunk_size_bytes,
                num_kv_heads=dflash_kv_heads,
                head_idx=head_idx,
                num_users=num_users,
                config_id=config_id,
                chunk_size_global=chunk_size_global,
                # None on the single-stage path (addresses come from `cache`); the gathered layout of
                # the owning rank under pipeline parallelism, where `cache` is None.
                stage_layout=dflash_stage_of.get(name),
                first_layer=dflash_first_layer,
            )

    if dflash_latent is not None:
        sliding_window = dflash_latent.get("sliding_window")
        if sliding_window is not None:
            populate_kv_chunk_address_table_dflash_snapshot(
                lookup_table=table,
                ring_size=sliding_window,
                chunk_size_bytes=configs[DFLASH_LATENT_CONFIG_NAME].chunk_size_bytes,
                num_users=num_users,
                config_id=table.config_id_of(DFLASH_LATENT_CONFIG_NAME),
                stage_layout=dflash_latent["stage_layout"],
            )
        else:
            # The verifier's block-cyclic walk, driven by the gathered layout: the stage's first_layer already is
            # the global row (dflash_first_layer + i), so no layer_rows map. tt_kvpe_cache is unused on this path.
            populate_kv_chunk_address_table_block_cyclic(
                lookup_table=table,
                config=configs[DFLASH_LATENT_CONFIG_NAME],
                mesh_device=mesh_device,
                mesh_shape=mesh_shape,
                seq_len=seq_len,
                sp_axis=sp_axis,
                tt_kvpe_cache=None,
                chunk_size_bytes=configs[DFLASH_LATENT_CONFIG_NAME].chunk_size_bytes,
                num_users=num_users,
                config_id=table.config_id_of(DFLASH_LATENT_CONFIG_NAME),
                stage_layout=dflash_latent["stage_layout"],
                chunk_size_global=chunk_size_global,
                tp_axis=tp_axis if kv_dedup else None,
            )

    for name, (kind, spec) in kda_configs.items():
        populate_kv_chunk_address_table_kda(
            lookup_table=table,
            config=configs[name],
            mesh_shape=mesh_shape,
            sp_axis=sp_axis,
            tp_axis=tp_axis,
            geometry=spec.geometry,
            kind=kind,
            num_users=num_users,
            config_id=table.config_id_of(name),
            stage_layout=spec.layout(kind),
            layer_rows=spec.layer_rows,
        )

    if window_snapshot is not None:
        window.populate_snapshot(table, table.config_id_of(window_name), window_ids, window_stage, sp_axis)

    if kvpe_restore_stage is not None:
        # Keep the public layer axis and the store object roster canonical.
        cfg = disagg.KvChunkAddressTableConfig()
        primary = configs[kvpe_config_name]
        cfg.num_layers = kvpe_restore_stage["count"]
        cfg.num_slots = primary.num_slots
        cfg.max_sequence_length = primary.max_sequence_length
        cfg.chunk_n_tokens = primary.chunk_n_tokens
        cfg.chunk_size_bytes = primary.chunk_size_bytes
        replica = disagg.KvChunkAddressTable(cfg)
        populate_kv_chunk_address_table_block_cyclic(
            lookup_table=replica,
            config=cfg,
            mesh_device=mesh_device,
            mesh_shape=mesh_shape,
            seq_len=seq_len,
            sp_axis=sp_axis,
            tt_kvpe_cache=caches[0][1],
            chunk_size_bytes=cfg.chunk_size_bytes,
            num_users=num_users,
            config_id=0,
            stage_layout=[dict(kvpe_restore_stage, first_layer=0)],
            tp_axis=tp_axis if kv_dedup else None,
            chunk_size_global=chunk_size_global,
        )
        table.add_restore_replica(table.config_id_of(kvpe_config_name), kvpe_restore_stage["first_layer"], replica)
    return serialize_prebuilt_kv_chunk_table(table=table, path=path)
