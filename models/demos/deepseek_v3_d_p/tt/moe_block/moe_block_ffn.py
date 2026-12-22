# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""A prefill model's MoE layers on the MoE block (models/demos/deepseek_v3_d_p/tt/moe_block/moe_block.py, the
ttnn.experimental.moe_block C++ ops): router, shared expert, latent projections and routed experts in one call, on the
post-ffn_norm residual as it is.

    x [1, 1, S/SP, H/TP] bf16 TILE (ffn_norm's output: rows over the SP axis, columns over TP)
    -> MoEBlock -> routed + shared [1, 1, S/SP, H/TP] bf16 TILE (what TtMoe returns, unsqueezed)

Built by a prefill block (kimi_k3/block.py, tt_prefill_block.py) whose model's adapter runs the block (moe_impl.py).
Everything model-specific comes from that adapter: the dims from its model_config's fields (moe_impl.moe_block_dims);
per layer, the gate (rows permuted to the block's expert order), the shared expert and a latent MoE's latent pair from
its checkpoint (adapter.moe_block_nonrouted_weights); the routed experts laid out on the device from TtMoe's bfp4 ttnn
cache (cache_path, else adapter.moe_block_routed_cache) by flat_gather.

Expert order: TtMoe holds checkpoint expert gtab[group, chip, le] in slot le of a chip (ExpertMapping, column-major;
group / chip the chip's coordinates off / along the SP axis); the block's chip n (block_order_perm) holds expert
b = n EPC + le there. The experts stay where TtMoe put them and the gate's rows (and bias) are permuted to match.

One MoEBlock (and its MoEBlockResources) per (mesh, chunk) serves every layer, built at the first call (after the
model's own ops placed their L1); each layer holds its MoEBlockWeights. The block's persistent words live in L1_SMALL;
MoEBlockFfnOptions holds the block's few non-default choices (the combine's snap, ...), production's by default.
release_blocks(mesh) frees the blocks' resources (persistent L1_SMALL / L1 / DRAM) at once: call it before closing the
mesh (else they stay allocated until garbage collection, and the resources fail on a closed mesh).
"""

from __future__ import annotations

import itertools
import os
import time
import weakref
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import torch
from loguru import logger

import ttnn
from models.demos.common.prefill.packed_activations import activation_prefix, pad_activation
from models.demos.deepseek_v3_d_p.tt.moe_block.flat_gather import (
    flat_face_map,
    flat_weights_module,
    gather,
    gather_batches,
)
from models.demos.deepseek_v3_d_p.tt.moe_block.moe_block import MoEBlock, MoEBlockWeights, sp_tp, to_mesh_order
from models.demos.deepseek_v3_d_p.tt.moe_impl import (
    model_adapter,
    moe_block_dims,
    moe_block_words_slab,
    validate_moe_block_capacity,
)

moe_block_utils = ttnn._ttnn.operations.experimental.moe_block

LINKS = 2
GATHER_EXPERTS = 4  # (local experts a flat_gather batch)
_BLOCKS: dict = {}  # (id(mesh), chunk, forward_chunks, options) -> (mesh, MoEBlockResources, MoEBlock, token)
# The layers using a cached block: key -> [its token, the live TtMoEBlockFfn using it]. A block lives as long as a
# layer of a model uses it - the layers of one model (its MTP layer too) share it; when the last is collected (the
# model deleted), the block's resources (persistent L1_SMALL words, L1 arena, DRAM) are released with it, so a second
# model on the mesh finds them free.
_BLOCK_USERS: dict = {}
_TOKENS = itertools.count()
_FACE_MAPS: dict = {}  # ((H, I, E, the plan's packing fields), experts a batch) -> gather_batches of flat_face_map


def release_blocks(mesh_device=None):
    """Drop the cached blocks (of mesh_device; None: of every mesh) and release their resources (arena, words) now."""
    for key in [k for k in list(_BLOCKS) if mesh_device is None or k[0] == id(mesh_device)]:
        res = _BLOCKS.pop(key)[1]
        _BLOCK_USERS.pop(key, None)
        res.release()


def _unuse_block(key, token) -> None:
    """A layer using the block at `key` was collected: the block goes with its last user (see _BLOCK_USERS)."""
    users = _BLOCK_USERS.get(key)
    if users is None or users[0] != token:  # (released already, or since rebuilt)
        return
    users[1] -= 1
    if users[1] > 0:
        return
    del _BLOCK_USERS[key]
    res = _BLOCKS.pop(key)[1]
    try:
        res.release()
    except Exception as e:  # (the mesh closed first: its memory went with it)
        logger.warning(f"MoE block: releasing the block of a collected model failed ({e})")


@dataclass(frozen=True)
class MoEBlockFfnOptions:
    """The MoE block's choices a caller may change; None / the defaults are production's.

    combine_snap: the combine's snap q (a power of two: every routed term rounded to a whole number of q and summed as
        an int32 count of q, so the sum is bit-identical in any landing order, saturating at (2^31 - 1) q); None: the
        MoEBlockConfig default (2^-14); 0: off.
    combine_landing: the combine's landing pool (CombineLanding): "rings" (one ring a source chip, in the accumulators'
        L1), "shared" (slot grants from one free list), "flat_cores" (rings in the flat expert cores' free L1),
        "shared_flat_cores" (shared's grants on flat_cores' slots); None: the planner's (rings or flat_cores, ranked).
    sp_axis: the mesh axis SP runs on (1: the 4x4 tray-half stage, SP on the axis-1 ring, TP on the axis-0 line); the
        block's ops run on the transposed mesh (MoEBlockConfig.sp_axis)."""

    combine_snap: Optional[float] = None
    combine_landing: Optional[str] = None
    sp_axis: int = 0


@dataclass
class MoEBlockPacking:
    """Shared padding information for all MoE layers. Eager forwards use the chunks (empty ones
    at the tail); traced: its metadata words on device (common/prefill/prefill_chunk.py forward_metadata_words - the
    runtime's persistent record, rewritten before every replay). The block's planner reads each chunk's real rows from
    them and skips the pad rows (a partial chunk's, ahead of a full one too); nothing else is built."""

    chunks: Optional[list] = None
    forward_metadata: Optional[ttnn.Tensor] = None

    def ffn_kwargs(self) -> dict:
        assert (self.chunks is None) != (self.forward_metadata is None), "MoEBlockPacking: chunks or forward_metadata"
        return dict(chunks=self.chunks) if self.chunks is not None else dict(forward_metadata=self.forward_metadata)


def _combine_config(opts: "MoEBlockFfnOptions"):
    """The combine's CombineConfig for these options (None: MoEBlock's default)."""
    if opts.combine_landing is None:
        return None
    landing = {
        "rings": moe_block_utils.CombineLanding.Rings,
        "shared": moe_block_utils.CombineLanding.Shared,
        "flat_cores": moe_block_utils.CombineLanding.FlatCores,
        "shared_flat_cores": moe_block_utils.CombineLanding.SharedFlatCores,
    }[opts.combine_landing]
    cc = moe_block_utils.CombineConfig()
    cc.landing = landing
    return cc


def _gtab(mesh, epc, sp_axis: int = 0):
    """gtab[group, chip, le]: the checkpoint expert TtMoe holds in slot le of the chip at coordinate chip along the SP
    axis and group off it (SP on axis 0: chip (r, c) is gtab[c, r]; on axis 1: gtab[r, c])."""
    from models.demos.deepseek_v3_d_p.tt.moe.init_helpers import ExpertMapping

    shape = tuple(mesh.shape)
    return ExpertMapping.create_global_expert_idx_table(
        experts_per_chip=epc, dispatch_group_size=shape[sp_axis], num_dispatch_groups=shape[1 - sp_axis]
    )


def block_order_perm(mesh, epc, sp_axis: int = 0) -> torch.Tensor:
    """perm[b]: the checkpoint expert the block holds as expert b = n epc + le - the one TtMoe keeps in slot le of the
    mesh chip that is the block's chip n (to_mesh_order: with SP on axis 1 mesh chip (mr, mc) is the block's (mc, mr)).
    """
    gtab = _gtab(mesh, epc, sp_axis)
    SP, TP = sp_tp(mesh.shape, sp_axis)
    perm = []
    for n in range(SP * TP):
        sr, tc = divmod(n, TP)
        mr, mc = (sr, tc) if sp_axis == 0 else (tc, sr)
        group, chip = (mc, mr) if sp_axis == 0 else (mr, mc)
        perm.extend(int(gtab[group, chip, le]) for le in range(epc))
    return torch.tensor(perm, dtype=torch.long)


def host_weights(mesh, dims, layer_idx: int, adapter, hf_config=None, sp_axis: int = 0):
    """The layer's non-routed weights (the model adapter's moe_block_nonrouted_weights) in the block's expert order:
    dict of float32 torch tensors (router weight / bias, shared gate / up / down, a latent MoE's latent down / up /
    norm). router_bias: the score correction bias; a model whose router has none leaves it out (or None)."""
    R, C = tuple(mesh.shape)
    perm = block_order_perm(mesh, dims.num_experts // (R * C), sp_axis)
    w = adapter.moe_block_nonrouted_weights(layer_idx, hf_config)
    for k in ("router_weight", "router_bias"):
        if w.get(k) is not None:
            w[k] = w[k][perm].contiguous()
    return w


_CACHE_LISTINGS: dict = {}  # cache dir -> {tensor name: tensorbin}: one directory listing a dir, not one glob a file


_ROUTED_DTYPE_TAG = {ttnn.bfloat4_b: "BFLOAT4_B", ttnn.bfloat8_b: "BFLOAT8_B"}


def _atomic_dump_tensor(path: Path, tensor) -> None:
    tmp = path.with_name(f"{path.stem}.tmp.{os.getpid()}.tensorbin")
    try:
        ttnn.dump_tensor(str(tmp), tensor, mode=ttnn.DumpTensorMode.LOCAL)
        os.replace(tmp, path)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _head_cache_stem(layer_idx: int, head_key: tuple, sp_axis: int) -> str:
    gx, gy, mt, kb, dtype_s = head_key
    dt = dtype_s.rsplit(".", 1)[-1]
    return f"layer_{layer_idx}.moe_head.{gx}x{gy}_mt{mt}_kb{kb}_{dt}_sp{sp_axis}"


def _head_cache_paths(cache: Path, layer_idx: int, head_key: tuple, sp_axis: int) -> dict[str, Path]:
    stem = _head_cache_stem(layer_idx, head_key, sp_axis)
    return {field: cache / f"{stem}.{field}.tensorbin" for field in ("w", "w_router", "router_bias", "router_index")}


def _tail_cache_path(cache: Path, layer_idx: int, sp_axis: int) -> Path:
    return cache / f"layer_{layer_idx}.moe_tail.w_up_sp{sp_axis}.tensorbin"


def _load_cached_head(mesh, cache: Path, layer_idx: int, head_key: tuple, sp_axis: int):
    paths = _head_cache_paths(cache, layer_idx, head_key, sp_axis)
    if not all(fp.is_file() for fp in paths.values()):
        return None
    loaded = {k: ttnn.load_tensor(str(fp), device=mesh) for k, fp in paths.items()}
    return ttnn.experimental.moe_block.MoEHeadWeights(
        loaded["w"], loaded["w_router"], loaded["router_bias"], loaded["router_index"]
    )


def _dump_cached_head(cache: Path, layer_idx: int, head_key: tuple, sp_axis: int, head) -> None:
    paths = _head_cache_paths(cache, layer_idx, head_key, sp_axis)
    try:
        cache.mkdir(parents=True, exist_ok=True)
        for field, fp in paths.items():
            if not fp.is_file():
                _atomic_dump_tensor(fp, getattr(head, field))
    except OSError as exc:
        logger.debug(f"MoE block layer {layer_idx}: skipping head weight cache dump to {cache}: {exc}")


def _load_cached_tail(mesh, cache: Path, layer_idx: int, sp_axis: int):
    fp = _tail_cache_path(cache, layer_idx, sp_axis)
    return ttnn.load_tensor(str(fp), device=mesh) if fp.is_file() else None


def _dump_cached_tail(cache: Path, layer_idx: int, sp_axis: int, w_up) -> None:
    fp = _tail_cache_path(cache, layer_idx, sp_axis)
    if fp.is_file():
        return
    try:
        cache.mkdir(parents=True, exist_ok=True)
        _atomic_dump_tensor(fp, w_up)
    except OSError as exc:
        logger.debug(f"MoE block layer {layer_idx}: skipping tail weight cache dump to {cache}: {exc}")


def _cache_routed_experts(
    mesh,
    layer_idx: int,
    rw: list[dict],
    cache: Path,
    *,
    sp_axis: int = 0,
    dtype: ttnn.DataType = ttnn.bfloat4_b,
) -> int:
    """Persist missing routed-expert tensorbins to `cache` in TtRoutedExpert's placement-agnostic host TILE format.

    Each projection is stacked in ExpertMapping order (matching `device_sources` + `block_order_perm`) and written via
    host-only `ttnn.as_tensor(..., cache_file_name=..., cache_dump_mode=LOCAL)`. Existing files are skipped so partial
    rebuilds only convert missing projections. Returns the number of tensorbins written."""
    from models.demos.deepseek_v3_d_p.tt.moe.init_helpers import ExpertMapping

    mesh_rows, mesh_cols = tuple(mesh.shape)
    num_devices = mesh_rows * mesh_cols
    num_experts = len(rw)
    assert num_experts % num_devices == 0, f"MoE block: {num_experts} routed experts not divisible by {num_devices}"
    epc = num_experts // num_devices
    tag = _ROUTED_DTYPE_TAG[dtype]
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    mapper = ExpertMapping.get_weights_mesh_mapper(mesh)
    written = 0
    for le in range(epc):
        stems = {proj: cache / f"layer_{layer_idx}.routed_expert.local_{le}_{proj}" for proj in ("gate", "up", "down")}
        missing = [
            proj for proj, stem in stems.items() if not Path(f"{stem}_dtype_{tag}_layout_TILE.tensorbin").is_file()
        ]
        if not missing:
            continue
        gate_w, up_w, down_w = ExpertMapping.gather_weights_for_mesh_distribution(
            rw, le, mesh_rows, mesh_cols, epc, sp_axis=sp_axis
        )
        by_proj = {"gate": gate_w, "up": up_w, "down": down_w}
        for proj in missing:
            stacked = torch.stack([w.T.contiguous() for w in by_proj[proj]], dim=0)
            in_f, out_f = stacked.shape[1], stacked.shape[2]
            stacked = stacked.reshape(mesh_rows, mesh_cols, in_f, out_f)
            t = ttnn.as_tensor(
                stacked,
                mesh_mapper=mapper,
                layout=ttnn.TILE_LAYOUT,
                dtype=dtype,
                cache_file_name=str(stems[proj]),
                cache_dump_mode=ttnn.DumpTensorMode.LOCAL,
            )
            del t, stacked
            written += 1
    if written:
        _CACHE_LISTINGS.pop(cache, None)
        logger.info(f"MoE block layer {layer_idx}: wrote {written} routed-expert tensorbins to {cache}")
    return written


def _cached_tensorbin(cache, name: str) -> Path:
    """The tensorbin TtMoe's as_tensor wrote for cache_file_name `name` (`{name}_dtype_{dtype}_layout_{layout}`): the
    bfp4 TILE name first (one stat), else a lookup in the directory's listing - a K3 layer reads 168 of them from a
    directory of tens of thousands of entries, which a glob a file lists in full each time."""
    cache = Path(cache)
    direct = cache / f"{name}_dtype_BFLOAT4_B_layout_TILE.tensorbin"
    if direct.is_file():
        return direct
    for refresh in (False, True):
        listing = None if refresh else _CACHE_LISTINGS.get(cache)
        if listing is None:
            listing = {}
            with os.scandir(cache) as it:
                for e in it:
                    if e.name.endswith(".tensorbin") and "_dtype_" in e.name:
                        listing.setdefault(e.name.split("_dtype_", 1)[0], []).append(e.name)
            _CACHE_LISTINGS[cache] = listing
        hits = sorted(listing.get(name, []))
        if hits:
            return cache / hits[0]
    raise AssertionError(f"MoE block: no {name} in {cache}")


def device_sources(mesh, layer_idx: int, epc: int, cache, experts=None):
    """TtMoe's cached routed experts of a layer straight to DRAM (bfp4 as stored, interleaved): flat_gather's sources,
    s = le * 3 + (0 gate, 1 up, 2 down) - each [1, 1, in, out] a chip (W^T: the flat op's orientation). experts: the
    local experts to load (default all epc), s counted from the first."""
    srcs = []
    for le in range(epc) if experts is None else experts:
        for proj in ("gate", "up", "down"):
            path = _cached_tensorbin(cache, f"layer_{layer_idx}.routed_expert.local_{le}_{proj}")
            assert "BFLOAT4_B" in path.name, f"flat_gather copies bfp4 faces: {path.name}"
            # (straight to the device, as TtMoe loads its cache - no host tensor of all 32 chips in Python)
            t = ttnn.load_tensor(str(path), device=mesh)
            if t.memory_config().buffer_type != ttnn.BufferType.DRAM or t.memory_config().is_sharded():
                t = ttnn.to_memory_config(t, ttnn.DRAM_MEMORY_CONFIG)
            srcs.append(t)
    return srcs


class TtMoEBlockFfn:
    """One MoE layer on the shared MoE block: __call__(ffn_norm's x [1, 1, S/SP, H/TP]) -> [1, 1, S/SP, H/TP]."""

    def __init__(
        self,
        mesh_device,
        model_cfg,
        layer_idx: int,
        hf_config=None,
        cache_path=None,
        state_dict=None,
        options: Optional[MoEBlockFfnOptions] = None,
    ):
        self.mesh, self.layer_idx, self.hf_config = mesh_device, int(layer_idx), hf_config
        self.options = options or MoEBlockFfnOptions()
        self.cache = Path(cache_path) if cache_path is not None else None
        # (everything model-specific comes from the model's adapter: moe_impl.py)
        self.adapter = model_adapter(model_cfg)
        self.dims, self.act = moe_block_dims(model_cfg)
        self.words_slab = moe_block_words_slab(model_cfg)
        # (a TtPrefillBlock state dict holding the MoE's host weights - gate_weights, shared_expert_weights,
        # routed_expert_weights, K3: latent_weights. When a cache_path is given, persist any missing routed-expert
        # tensorbins immediately and drop the reference so _LazyLayers frees this layer's host tensors before loading
        # the next layer instead of pinning every layer's experts in host RAM.)
        has_routed_sd = bool(state_dict and state_dict.get("routed_expert_weights") is not None)
        if has_routed_sd and self.cache is not None:
            _cache_routed_experts(
                self.mesh,
                self.layer_idx,
                state_dict["routed_expert_weights"],
                self.cache,
                sp_axis=self.options.sp_axis,
            )
            self.host_sd = None
        else:
            self.host_sd = state_dict if has_routed_sd else None
        # (this layer's weights in the ops' layouts, made at the first call that needs them: each part kept by what its
        # layout depends on - _packing - so a block with another plan gets weights laid out for it)
        self._heads: dict = {}  # head packing key -> MoEHeadWeights
        self._routed_w: dict = {}  # routed packing key -> (gidx, w_gu, w_d)
        self._w_up = None  # (a latent model's tail W': its layout does not depend on the chunk)
        self._prepared: dict = {}  # (head key, routed key) -> MoEBlockWeights
        self._block_uses: set = set()  # (block key, its token): the cached blocks this layer uses (_BLOCK_USERS)
        self._by_block: dict = {}  # id(block) -> (block, its MoEBlockWeights): a call's lookup, no planning

    def _block(self, chunk, forward_chunks: int = 1):
        validate_moe_block_capacity(forward_chunks)
        opts = self.options
        key = (id(self.mesh), chunk, int(forward_chunks), opts)
        hit = _BLOCKS.get(key)
        if hit is not None and hit[0] is not self.mesh:  # (another mesh at this id: its block goes now)
            _BLOCKS.pop(key)[1].release()
            _BLOCK_USERS.pop(key, None)
            hit = None
        if hit is None:
            cfg = moe_block_utils.MoEBlockConfig(
                chunk_tokens=chunk,
                num_links=LINKS,
                persist_l1_small=True,  # (the ops' words in L1_SMALL: MoEBlock)
            )
            cfg.sp_axis = opts.sp_axis
            cfg.forward_chunks = int(forward_chunks)
            cfg.chunk_aligned = forward_chunks > 1
            if opts.combine_snap is not None:  # (else the config's default snap)
                cfg.combine_snap = opts.combine_snap
            # (the model's slab, the one its mesh opened L1_SMALL for: moe_impl.moe_block_words_slab)
            cfg.words_slab_bytes = self.words_slab
            dtypes = moe_block_utils.MoEDtypes()
            t0 = time.time()
            res = moe_block_utils.MoEBlockResources(self.mesh, self.dims, cfg, dtypes)
            block = MoEBlock(
                self.mesh,
                res,
                dtypes=dtypes,
                max_tokens_per_expert=max(chunk, 256),
                # (the flat plan's own choices: the gate/up read pieces from its weight block's bytes, the sub-blocks
                # fitted into the combine's arena)
                layout=moe_block_utils.FlatLayoutOptions(),
                combine=_combine_config(opts),
            )
            logger.info(f"MoE block: {opts}, flat layout {block.expert_kw['layout']}")
            logger.info(
                f"MoE block: built for chunk {chunk} at layer {self.layer_idx} in {time.time() - t0:.1f} s - "
                f"accumulators {block.accumulators}, capacity {block.expert_kw['max_tokens_per_expert']}, arena "
                f"{block.arena_spec.memory_config.shard_spec.shape[0] * 64 >> 10} KB a core"
            )
            fit = moe_block_utils.plan_moe_head(res, dtypes, block.accumulators)
            if fit.ok and len(fit.planned):
                p, lay = fit.planned[0], fit.planned[0].layout
                logger.info(
                    f"MoE block: head engine {lay.engine_columns}x{lay.engine_rows}, MT {lay.row_tiles_per_core}, "
                    f"{lay.row_chunks} chunk(s), KB {lay.k_step_tiles}, "
                    f"predicted {p.predicted_us:.0f} us {fit.note}"
                )
            hit = _BLOCKS[key] = (self.mesh, res, block, next(_TOKENS))
            _BLOCK_USERS[key] = [hit[3], 0]
        if (key, hit[3]) not in self._block_uses:  # (this layer uses the block: it lives while a user does)
            self._block_uses.add((key, hit[3]))
            _BLOCK_USERS[key][1] += 1
            weakref.finalize(self, _unuse_block, key, hit[3])
        return hit[2]

    # The flat plan's fields the routed experts' layout is made from (flat_weight_regions / flat_weight_shapes): the
    # weights module's FLAT_PACKING_FIELDS (the gate/up weight slots and their column groups, the down cores' columns,
    # DRAM bank patterns and region bases, the banks).
    _ROUTED_PACKING = flat_weights_module().FLAT_PACKING_FIELDS

    @classmethod
    def _routed_key(cls, flat: dict) -> tuple:
        """The flat plan's _ROUTED_PACKING fields, hashable (nested lists frozen: the down cores' bank patterns)."""
        frozen = lambda v: tuple(frozen(x) for x in v) if isinstance(v, (list, tuple)) else v  # noqa: E731
        return tuple((k, frozen(flat.get(k))) for k in cls._ROUTED_PACKING)

    @staticmethod
    def _routed_layout(block) -> dict:
        """Use the streaming plan already fitted to the combine arena, including its weight layout."""
        return block.plan.flat_plan.as_dict()

    def _packing(self, block) -> tuple:
        """(head key, routed key): what this layer's prepared weights' layouts depend on, for the block. The chunk picks
        the block's plans, so two blocks may need differently packed weights:
        * the head's (prepare_moe_head_weights): its planned layout's GX x GY matmul cores (the regions, GY K blocks
          dealt round-robin over a column's cores), MT (the gate / up and down pass widths) and K step KB (the blocks'
          K rows) and the shared expert's weight dtype. The layer's mesh fixes the fabric packet capacity.
          Row chunks and router iterations do not change the pack.
        * the routed experts' (flat_gather): the flat plan's _ROUTED_PACKING fields.
        The tail's W' (prepare_moe_tail_weights) is laid out by the engine's columns and K ranges, from the grid and
        the model's dims - the same at every chunk."""
        fit = moe_block_utils.plan_moe_head(block.resources, block.dtypes, block.accumulators)
        assert fit.ok and len(fit.planned), f"MoE block layer {self.layer_idx}: the head does not plan: {fit.reason}"
        lay = fit.planned[0].layout
        head = (
            lay.engine_columns,
            lay.engine_rows,
            lay.row_tiles_per_core,
            lay.k_step_tiles,
            str(block.dtypes.shared_weights),
        )
        return head, self._routed_key(self._routed_layout(block))

    def _routed(self, block, sources=None):
        """This layer's flat expert tensors (gidx, w_gu, w_d), laid out on the device from TtMoe's bfp4 cache - or from
        sources(experts): the same plain sources (s = le * 3 + gate / up / down, [1, 1, in, out] bfp4 a chip, DRAM) made
        some other way (_host_sources)."""
        fw = flat_weights_module()
        R, C = tuple(self.mesh.shape)
        N, E = R * C, self.dims.num_experts
        epc, Hr, I = E // N, self.dims.routed_width, self.dims.routed_expert_hidden_dim
        lay = self._routed_layout(block)
        key = (Hr, I, epc, self._routed_key(lay))  # (the face map is a function of the plan's packing fields)
        # (the layer's sources go to DRAM GATHER_EXPERTS local experts at a time and are freed after their gather:
        # all 3 epc of them next to the laid-out dest held one layer's routed weights twice - 65 MB a bank on K3, which
        # the last layer of an SC4 stage at 100 slots did not have)
        per = GATHER_EXPERTS
        t0 = time.time()
        batches = _FACE_MAPS.get((key, per))
        if batches is None:
            maps = flat_face_map(Hr, I, epc, lay)
            NT = (Hr // 32) * (I // 32)
            batches = _FACE_MAPS[(key, per)] = gather_batches(maps, NT, epc, per)
            del maps
            logger.info(
                f"MoE block gather: face maps in {time.time() - t0:.0f} s, {len(batches)} batches of {per} experts"
            )
        shapes = fw.flat_weight_shapes(Hr, I, epc, lay)
        dst = {
            n: fw.uninitialized_bank_sharded(*shapes[n], lay["dram_banks"], ttnn.bfloat4_b, self.mesh)
            for n in ("w_gu", "w_d")
        }
        if sources is not None:
            cache = "host weights"  # (the log's label: no TtMoe cache, no checkpoint looked up)
        else:
            cache = self.cache
            if cache is None:
                assert self.adapter is not None, "MoE block: a model without an adapter gives its cache_path"
                cache = self.adapter.moe_block_routed_cache(tuple(self.mesh.shape), self.options.sp_axis)
                assert (
                    cache is not None
                ), f"MoE block: {type(self.adapter).__name__} gives its TtMoe cache as cache_path"
        for n in dst:
            pages = (int(dst[n].shape[-2]) // 32) * (int(dst[n].shape[-1]) // 32)
            got = sum(int(sub[n][0].numel()) for _, _, sub in batches)
            assert pages == got, f"{n}: {pages} pages, the face map {got}"
        t_load = t_gather = 0.0
        n_srcs = 0
        for e0, e1, sub in batches:
            t1 = time.time()
            srcs = (
                sources(range(e0, e1))
                if sources is not None
                else device_sources(self.mesh, self.layer_idx, epc, cache, experts=range(e0, e1))
            )
            t2 = time.time()
            for n, (rows, fm) in sub.items():
                gather(self.mesh, srcs, fm, dst[n], pages=rows)
            for t in srcs:
                ttnn.deallocate(t)
            n_srcs += len(srcs)
            t_load, t_gather = t_load + t2 - t1, t_gather + time.time() - t2
        gids = torch.arange(E, dtype=torch.int32).reshape(N, 1, epc)  # (the block's chip n holds n epc ..)
        gids = gids[to_mesh_order(list(range(N)), self.mesh.shape, self.options.sp_axis)]  # (in device order)
        gidx = ttnn.from_torch(
            gids,
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=self.mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ShardTensorToMesh(self.mesh, dim=0),
        )
        logger.info(
            f"MoE block layer {self.layer_idx}: {n_srcs} tensorbins to DRAM {t_load:.0f} s, gather {t_gather:.1f} s "
            f"in {len(batches)} batches ({cache})"
        )
        return gidx, dst["w_gu"], dst["w_d"]

    def _host_sources(self, experts):
        """The state dict's routed experts as flat_gather's plain sources (device_sources' layout): per local expert le
        and projection, chip n's expert n * epc + le transposed to [in, out], bfp4 in DRAM - a batch of experts at a
        time, so the host holds one projection of every chip at once (not the layer packed)."""
        R, C = tuple(self.mesh.shape)
        N = R * C
        epc = self.dims.num_experts // N
        rw = self.host_sd["routed_expert_weights"]
        E = self.dims.num_experts
        assert len(rw) == E, f"MoE block: {len(rw)} routed experts in the state dict, the model has {E}"
        same = N > 1 and all(rw[n * epc + i] is rw[i] for n in range(1, N) for i in range(epc))
        srcs = []
        for le in experts:
            for proj in ("gate_proj", "up_proj", "down_proj"):
                if same:
                    x, mapper = rw[le][proj].T.contiguous().reshape(1, 1, *rw[le][proj].T.shape), None
                else:
                    chips = to_mesh_order(list(range(N)), self.mesh.shape, self.options.sp_axis)  # (device order)
                    x = torch.stack([rw[n * epc + le][proj].T for n in chips]).unsqueeze(1).contiguous()
                    mapper = ttnn.ShardTensorToMesh(self.mesh, dim=0)
                srcs.append(
                    ttnn.from_torch(
                        x,
                        dtype=ttnn.bfloat4_b,
                        layout=ttnn.TILE_LAYOUT,
                        device=self.mesh,
                        memory_config=ttnn.DRAM_MEMORY_CONFIG,
                        mesh_mapper=mapper if mapper is not None else ttnn.ReplicateTensorToMesh(self.mesh),
                    )
                )
                del x
        return srcs

    def _host_sd_weights(self):
        """The non-routed weights from the state dict (the model's expert order: no permutation), as host_weights.

        Falls back to the adapter (`moe_block_nonrouted_weights`) for any category absent from a partial state dict
        (e.g. a cache rebuild where gate or shared-expert weights were not loaded into `state_dict`)."""
        sd = self.host_sd
        g, s = sd.get("gate_weights"), sd.get("shared_expert_weights")
        lat = sd.get("latent_weights")
        need_fallback = g is None or s is None or (self.dims.latent_dim is not None and lat is None)
        fb = None
        if need_fallback:
            assert self.adapter is not None, (
                "MoE block: partial state_dict missing gate_weights / shared_expert_weights "
                "and no model adapter available to fall back to"
            )
            fb = self.adapter.moe_block_nonrouted_weights(self.layer_idx, self.hf_config)
        w = {}
        if g is not None:
            bias = g.get("e_score_correction_bias")  # (absent: a router without a score correction bias)
            w["router_weight"] = g["weight"].float().contiguous()
            w["router_bias"] = None if bias is None else bias.float().contiguous()
        else:
            w["router_weight"] = fb["router_weight"].float().contiguous()
            w["router_bias"] = None if fb.get("router_bias") is None else fb["router_bias"].float().contiguous()
        if s is not None:
            w.update(gate=s["gate_proj"].float(), up=s["up_proj"].float(), down=s["down_proj"].float())
        else:
            w.update(gate=fb["gate"].float(), up=fb["up"].float(), down=fb["down"].float())
        if self.dims.latent_dim is not None:
            if lat is not None:
                w.update(
                    latent_down=lat["down_proj"].float(),
                    latent_up=lat["up_proj"].float(),
                    latent_norm=lat["norm"].float(),
                )
            else:
                assert (
                    fb is not None and "latent_down" in fb
                ), "MoE block: a latent model's state dict without latent_weights"
                w.update(
                    latent_down=fb["latent_down"].float(),
                    latent_up=fb["latent_up"].float(),
                    latent_norm=fb["latent_norm"].float(),
                )
        return w

    def _router_bias(self, bias):
        """The router's score bias as the head takes it ([E] fp32, added to every score before the top-k): the model's
        correction bias, zeros for a router without one. A softmax router has none (the bias would enter the selection
        but not the weights, which no model defines): one given for it is refused."""
        softmax = self.dims.router.score_func == moe_block_utils.RouterScoreFunc.Softmax
        if bias is None:
            return torch.zeros(self.dims.num_experts, dtype=torch.float32)
        assert not softmax, f"MoE block layer {self.layer_idx}: a softmax router takes no score correction bias"
        return bias

    def _weights(self, block):
        """This layer's MoEBlockWeights for the block: each part laid out for the block's plans (_packing) - made for
        the first block that needs that layout, reused by every block with the same one."""
        seen = self._by_block.get(id(block))
        if seen is not None and seen[0] is block:  # (held: its id is not reused while the entry lives)
            return seen[1]
        head_key, routed_key = self._packing(block)
        hit = self._prepared.get((head_key, routed_key))
        if hit is not None:
            self._by_block[id(block)] = (block, hit)
            return hit
        res = block.resources
        t0 = time.time()
        head, w_up = self._heads.get(head_key), self._w_up
        head_cache = self.cache if self.host_sd is None else None
        if head_cache is not None:
            if head is None:
                head = _load_cached_head(self.mesh, head_cache, self.layer_idx, head_key, self.options.sp_axis)
            if self.dims.latent_dim is not None and w_up is None:
                w_up = _load_cached_tail(self.mesh, head_cache, self.layer_idx, self.options.sp_axis)
        need_host = head is None or (self.dims.latent_dim is not None and w_up is None)
        fut, pool = None, None
        if need_host and self.host_sd is None:
            # (the checkpoint read + dequant on a thread while the routed experts' tensorbins load: ~9 s of a K3
            # layer's ~50 s hidden behind the NFS-bound reads)
            from concurrent.futures import ThreadPoolExecutor

            pool = ThreadPoolExecutor(max_workers=1)
            fut = pool.submit(
                host_weights,
                self.mesh,
                self.dims,
                self.layer_idx,
                self.adapter,
                self.hf_config,
                self.options.sp_axis,
            )
        routed = self._routed_w.get(routed_key)
        if routed is None:
            routed = (
                self._routed(block, sources=self._host_sources) if self.host_sd is not None else self._routed(block)
            )
            self._routed_w[routed_key] = routed
        t1 = time.time()
        if need_host:
            w = self._host_sd_weights() if self.host_sd is not None else fut.result()
            if pool is not None:
                pool.shutdown()
            w["router_bias"] = self._router_bias(w.get("router_bias"))
            host = lambda k: ttnn.from_torch(w[k], dtype=ttnn.float32)  # noqa: E731
            if head is None:
                head = ttnn.experimental.moe_block.prepare_moe_head_weights(
                    host("gate"),
                    host("up"),
                    host("down"),
                    host("latent_down") if "latent_down" in w else None,
                    host("router_weight"),
                    host("router_bias"),
                    resources=res,
                    dtypes=block.dtypes,
                    accumulators=block.accumulators,
                )
                if head_cache is not None:
                    _dump_cached_head(head_cache, self.layer_idx, head_key, self.options.sp_axis, head)
            if w_up is None and "latent_up" in w:
                w_up = ttnn.experimental.moe_block.prepare_moe_tail_weights(
                    host("latent_up"), host("latent_norm"), resources=res, row_blocks=block.row_blocks
                )
                if head_cache is not None:
                    _dump_cached_tail(head_cache, self.layer_idx, self.options.sp_axis, w_up)
            del w
        self._heads[head_key], self._w_up = head, w_up
        gidx, w_gu, w_d = routed
        weights = MoEBlockWeights(head=head, expert_ids=gidx, gate_up=w_gu, down=w_d, w_up=w_up)
        self._prepared[(head_key, routed_key)] = weights
        self._by_block[id(block)] = (block, weights)
        logger.info(
            f"MoE block layer {self.layer_idx}: weights for head {head_key}, {len(self._heads)} head / "
            f"{len(self._routed_w)} routed layouts held; routed {t1 - t0:.0f} s (the checkpoint read alongside), then "
            f"the head / tail weights {time.time() - t1:.0f} s; {time.time() - t0:.0f} s in all"
        )
        return weights

    def __call__(
        self,
        x,
        actual_isl: Optional[int] = None,
        padding_side: str = "right",
        actual_start: Optional[int] = None,
        metadata=None,
        forward_metadata=None,
        chunks=None,
        forward_chunks: Optional[int] = None,
        active_chunks: Optional[int] = None,
        residual_chunks: Optional[int] = None,
    ):
        """x: ffn_norm's [1, 1, S/SP, H/TP]. The padding as TtMoe takes it (main's one-chunk contract): actual_isl None
        - every row real; else the chunk's real tokens, from actual_start (None: 0) - eager, host-written words - or,
        on the traced path, metadata = main's (slot_id, actual_start, actual_end) device tensors (read on device every
        call; actual_isl then only turns padding awareness on, as in TtMoe). A packed forward (common/prefill/
        prefill_chunk.py: forward_chunks chunks back to back on each SP chip): forward_metadata = the forward's metadata
        words as one uint32 device tensor (traceable), or chunks = its PrefillChunks (eager); forward_chunks defaults to
        len(chunks), else 1. Padding tokens are not routed, dispatched or computed by the routed experts; the shared
        expert and tail can skip trailing empty chunks. active_chunks bounds the traced prefix in a chunk-aligned
        plan. Eager calls infer the prefix from the chunks. Whole groups within that prefix can share one block
        when their weights and buffers are compatible. residual_chunks describes the physical height when trailing empty
        slots were removed. The plan still uses the original capacity and every executed split is whole."""
        R = sp_tp(self.mesh.shape, self.options.sp_axis)[0]  # (SP: the token shards)
        F = int(forward_chunks) if forward_chunks is not None else (len(chunks) if chunks is not None else 1)
        if chunks is not None and forward_metadata is not None:
            raise ValueError("Provide either chunks or forward_metadata, not both")
        if active_chunks is not None and not 1 <= active_chunks <= F:
            raise ValueError(f"active_chunks={active_chunks} outside 1..{F}")
        rows = int(x.shape[-2])
        retained = F if residual_chunks is None else residual_chunks
        capacity_rows = rows
        if retained != F:
            if not 1 <= retained < F or rows % retained or active_chunks != retained:
                raise ValueError(f"Invalid compact MoE shape: {rows} rows for {retained} of {F} chunks")
            if chunks is None and forward_metadata is None:
                raise ValueError("Compact MoE inputs require packed padding metadata")
            capacity_rows = (rows // retained) * F
        block = self._block(capacity_rows * R, F)
        weights = self._weights(block)
        tmp = None
        if x.dtype != ttnn.bfloat16 or x.layout != ttnn.TILE_LAYOUT:
            x = tmp = ttnn.to_layout(ttnn.typecast(x, ttnn.bfloat16), ttnn.TILE_LAYOUT)
        span = {}
        if forward_metadata is not None or chunks is not None:
            assert actual_isl is None and metadata is None, "MoE block: a packed forward's padding or one chunk's"
            span = dict(metadata=forward_metadata) if forward_metadata is not None else dict(chunks=chunks)
        elif actual_isl is not None:
            assert padding_side == "right", f"MoE block: padding_side {padding_side!r} (main's chunks pad on the right)"
            assert F == 1, f"MoE block: a forward of {F} chunks takes forward_metadata or chunks"
            if metadata is not None:  # (traced: main's device scalars, read every call)
                span = dict(metadata=metadata)
            else:
                start = int(actual_start or 0)
                span = dict(actual_start=start, actual_end=start + int(actual_isl))
        if active_chunks is not None and F > 1:
            # Even a plan that runs all rows must validate the prefix against host metadata.
            span["live_chunks"] = active_chunks
        if retained < F:
            # The kernels have a fixed stride per split. Unaligned plans still need all splits.
            required = capacity_rows
            if block.chunk_aligned:
                per_split = block.chunks_per_split
                required = ((retained + per_split - 1) // per_split) * block.split_rows
            if rows < required:
                padded = pad_activation(x, required, consume=False)
                if tmp is not None:
                    ttnn.deallocate(tmp)
                x = tmp = padded
        y = block(x, weights, **span)
        if retained < F and y.shape[2] > rows:
            y = activation_prefix(y, rows, consume=True)
        if not getattr(block, "_logged_l1_small", False):  # (the block's persistent words, all made)
            from models.demos.deepseek_v3_d_p.tt.moe_block.moe_block import l1_small_bytes

            mv = ttnn.get_memory_view(self.mesh, ttnn.BufferType.L1_SMALL)
            logger.info(
                f"MoE block: L1_SMALL {l1_small_bytes(self.mesh)} B a bank allocated after its first call (the mesh "
                f"has {int(mv.total_bytes_allocated_per_bank) + int(mv.total_bytes_free_per_bank)} B)"
            )
            block._logged_l1_small = True
        if getattr(block, "_logged_arena", None) != block.arena_address:  # (where each call's arena lands)
            logger.info(
                f"MoE block layer {self.layer_idx}: arena at {block.arena_address} (was "
                f"{getattr(block, '_logged_arena', None)}); x {x.memory_config().buffer_type} {tuple(x.shape)}"
            )
            block._logged_arena = block.arena_address
        if tmp is not None:
            ttnn.deallocate(tmp)
        return y
