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
cache (cache_path, else adapter.moe_block_routed_cache) by flat_gather. Weights given as a state dict: TtMoEBlockFfn.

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
    model_config_of,
    moe_block_dims,
    moe_block_words_slab,
    validate_moe_block_capacity,
)

moe_block_utils = ttnn._ttnn.operations.experimental.moe_block

LINKS = 2
GATHER_EXPERTS = 4  # (local experts a flat_gather batch)
_BLOCKS: dict = (
    {}
)  # (id(mesh), chunk, forward_chunks, options, id(model_config), remap) -> (mesh, resources, block, token)
# The layers using a cached block: key -> [its token, the live TtMoEBlockFfn using it]. A block lives as long as a
# layer of a model uses it - the layers of one model (its MTP layer too) share it; when the last is collected (the
# model deleted), the block's resources (persistent L1_SMALL words, L1 arena, DRAM) are released with it, so a second
# model on the mesh finds them free.
_BLOCK_USERS: dict = {}
_TOKENS = itertools.count()
# ((H, I, E, the plan's packing fields), experts a batch) -> (gather_batches of flat_face_map, flat_weight_shapes)
_FACE_MAPS: dict = {}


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
    align_head_to_chunks: use one head row block per packed chunk so each token has the same TP owner and
        router sum order as a one-chunk forward. Dispatch, experts and combine still run once on all rows.
    sp_axis: the mesh axis SP runs on (1: the 4x4 tray-half stage, SP on the axis-1 ring, TP on the axis-0 line); the
        block's ops run on the transposed mesh (MoEBlockConfig.sp_axis).
    routed_weights_dtype: the routed experts' weights, bfloat4_b or bfloat8_b: the files written and read, and what the
        block runs on; None: bfloat4_b."""

    combine_snap: Optional[float] = None
    combine_landing: Optional[str] = None
    sp_axis: int = 0
    routed_weights_dtype: Optional[ttnn.DataType] = None
    align_head_to_chunks: bool = False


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


_NONROUTED_KEYS = ("gate_weights", "shared_expert_weights", "latent_weights")  # (of a TtPrefillBlock state dict)
_CACHE_LISTINGS: dict = {}  # cache dir -> {tensor name: tensorbin}: one directory listing a dir, not one glob a file
_ROUTED_DTYPE_TAG = {ttnn.bfloat4_b: "BFLOAT4_B", ttnn.bfloat8_b: "BFLOAT8_B"}


class RoutedExpertCache:
    """One layer's routed-expert tensorbins: the only place that names, writes and reads them. The files are
    TtRoutedExpert's (one a local expert and projection, every chip's expert in it, placement-agnostic host TILE), so a
    cache either MoE wrote serves the block.

    file_layer_idx: the layer number in the file names (TtMoEBlockFfn's cache_layer_idx_override, else its layer)."""

    PROJECTIONS = ("gate", "up", "down")

    def __init__(self, mesh, folder, file_layer_idx: int, num_experts: int, *, sp_axis: int = 0, dtype=ttnn.bfloat4_b):
        self.mesh, self.folder, self.file_layer_idx = mesh, Path(folder), int(file_layer_idx)
        self.num_experts, self.sp_axis, self.dtype = num_experts, sp_axis, dtype
        rows, cols = tuple(mesh.shape)
        assert num_experts % (rows * cols) == 0, f"MoE block: {num_experts} routed experts on a {rows}x{cols} mesh"
        self.experts_per_chip = num_experts // (rows * cols)
        self._tag = _ROUTED_DTYPE_TAG[dtype]

    def _name(self, local_expert: int, proj: str) -> str:
        """as_tensor's cache_file_name, to which it appends the dtype and layout (_file)."""
        return f"layer_{self.file_layer_idx}.routed_expert.local_{local_expert}_{proj}"

    def _file(self, local_expert: int, proj: str) -> Path:
        return self.folder / f"{self._name(local_expert, proj)}_dtype_{self._tag}_layout_TILE.tensorbin"

    def missing(self) -> list[tuple[int, str]]:
        """The (local expert, projection) pairs without a file."""
        pairs = itertools.product(range(self.experts_per_chip), self.PROJECTIONS)
        return [(le, proj) for le, proj in pairs if not self._file(le, proj).is_file()]

    def write_missing(self, weights: list[dict]) -> int:
        """Convert and write the missing files from the layer's experts (checkpoint order, gate_proj / up_proj /
        down_proj each), on the host; the existing ones are kept. Returns the number written."""
        from models.demos.deepseek_v3_d_p.tt.moe.init_helpers import ExpertMapping

        assert (
            len(weights) == self.num_experts
        ), f"MoE block: {len(weights)} routed experts in the state dict, the model has {self.num_experts}"
        missing = self.missing()
        if not missing:
            return 0
        self.folder.mkdir(parents=True, exist_ok=True)
        rows, cols = tuple(self.mesh.shape)
        mapper = ExpertMapping.get_weights_mesh_mapper(self.mesh)
        for le, pairs in itertools.groupby(missing, key=lambda pair: pair[0]):
            by_proj = dict(
                zip(
                    self.PROJECTIONS,
                    ExpertMapping.gather_weights_for_mesh_distribution(
                        weights, le, rows, cols, self.experts_per_chip, sp_axis=self.sp_axis
                    ),
                )
            )
            for _, proj in pairs:
                stacked = torch.stack([w.T.contiguous() for w in by_proj[proj]], dim=0)
                ttnn.as_tensor(
                    stacked.reshape(rows, cols, *stacked.shape[1:]),
                    mesh_mapper=mapper,
                    layout=ttnn.TILE_LAYOUT,
                    dtype=self.dtype,
                    cache_file_name=str(self.folder / self._name(le, proj)),
                    cache_dump_mode=ttnn.DumpTensorMode.LOCAL,
                )
        _CACHE_LISTINGS.pop(self.folder, None)
        logger.info(f"MoE block: wrote {len(missing)} layer_{self.file_layer_idx} routed-expert files to {self.folder}")
        return len(missing)

    def _find(self, local_expert: int, proj: str) -> Path:
        """The file to read: the TILE name first (one stat), else a lookup in the directory's listing - a K3 layer
        reads 168 of them from a directory of tens of thousands of entries, which a glob a file lists in full each
        time."""
        direct = self._file(local_expert, proj)
        if direct.is_file():
            return direct
        name = self._name(local_expert, proj)
        for refresh in (False, True):
            listing = None if refresh else _CACHE_LISTINGS.get(self.folder)
            if listing is None:
                listing = {}
                with os.scandir(self.folder) as it:
                    for e in it:
                        if e.name.endswith(".tensorbin") and "_dtype_" in e.name:
                            listing.setdefault(e.name.split("_dtype_", 1)[0], []).append(e.name)
                _CACHE_LISTINGS[self.folder] = listing
            hits = sorted(n for n in listing.get(name, []) if f"_dtype_{self._tag}_" in n)
            if hits:
                return self.folder / hits[0]
        raise AssertionError(f"MoE block: no {name} ({self._tag}) in {self.folder}")

    def load(self, experts=None) -> list:
        """The files straight to DRAM (as stored, interleaved): flat_gather's sources, s = le * 3 + (0 gate, 1 up,
        2 down) - each [1, 1, in, out] a chip (W^T: the flat op's orientation). experts: the local experts to load
        (default all), s counted from the first."""
        srcs = []
        for le in range(self.experts_per_chip) if experts is None else experts:
            for proj in self.PROJECTIONS:
                # (straight to the device, as TtMoe loads its cache - no host tensor of all 32 chips in Python)
                t = ttnn.load_tensor(str(self._find(le, proj)), device=self.mesh)
                if t.memory_config().buffer_type != ttnn.BufferType.DRAM or t.memory_config().is_sharded():
                    t = ttnn.to_memory_config(t, ttnn.DRAM_MEMORY_CONFIG)
                srcs.append(t)
        return srcs


class TtMoEBlockFfn:
    """One MoE layer on the shared MoE block: __call__(ffn_norm's x [1, 1, S/SP, H/TP]) -> [1, 1, S/SP, H/TP].

    Where the layer's weights come from:

        given                     routed experts                              router, shared expert, latent pair
        cache_path                its files                                   the checkpoint
        state_dict                the state dict; nothing is written          the state dict
        cache_path + state_dict   the cache's files, the missing ones first   the state dict
                                  written from the state dict
        neither                   the files of the adapter's default cache    the checkpoint
                                  (moe_block_routed_cache)

    - A file already in the cache always wins over the state dict's experts: it is never overwritten or compared (a log
      line says so). To run other experts, pass them without a cache_path or with an empty folder. The files do not
      record their source, so never give a shared cache_path with synthetic weights: later runs load them as real.
    - Whatever a state dict lacks of the router, shared expert and latent pair comes from the checkpoint. The adapter
      finds that by environment variable (its moe_block_nonrouted_weights), not from cache_path or the state dict.
    - A missing expert file is an error at the first call: the block never reads experts from the checkpoint. The runtime
      checks the cache at start-up and passes the missing experts in, or refuses to start.

    cache_path is a folder. Its files are named by layer_idx, or by cache_layer_idx_override for a model that names them
    otherwise; options.routed_weights_dtype is their precision. build_ttnn_cache writes them without building a block.
    """

    @staticmethod
    def build_ttnn_cache(
        routed_expert_weights: list[dict],
        mesh_device,
        model_cfg,
        layer_idx: int,
        cache_path,
        *,
        sp_axis: int = 0,
        routed_expert_weights_dtype=ttnn.bfloat4_b,
        cache_layer_idx_override: Optional[int] = None,
    ) -> int:
        """Write one layer's missing routed-expert files to cache_path on the host, with no device memory and no block
        (a mock mesh is enough). Existing files are kept, so an interrupted build resumes. Returns the number written.

        Only the routed experts: the block takes its router, shared expert and latent pair from the checkpoint, so TtMoe
        needs TtMoe.build_ttnn_cache's files instead."""
        assert routed_expert_weights, f"MoE block layer {layer_idx}: no routed experts to build the cache from"
        assert (
            routed_expert_weights_dtype in _ROUTED_DTYPE_TAG
        ), f"MoE block: {routed_expert_weights_dtype} routed experts (bfp4 or bfp8)"
        return RoutedExpertCache(
            mesh_device,
            cache_path,
            layer_idx if cache_layer_idx_override is None else cache_layer_idx_override,
            model_config_of(model_cfg).NUM_ROUTED_EXPERTS,
            sp_axis=sp_axis,
            dtype=routed_expert_weights_dtype,
        ).write_missing(routed_expert_weights)

    def __init__(
        self,
        mesh_device,
        model_cfg,
        layer_idx: int,
        hf_config=None,
        cache_path=None,
        state_dict=None,
        options: Optional[MoEBlockFfnOptions] = None,
        # The layer number in the routed-expert file names of cache_path (a folder), when it isn't layer_idx: a model
        # with a folder a layer may name every layer's files layer_0 (MiniMax-M3).
        cache_layer_idx_override: Optional[int] = None,
        *,
        host_source_cache: Optional[Path] = None,
    ):
        if cache_path is not None and host_source_cache is not None:
            raise ValueError("Choose either cache_path or host_source_cache for routed experts")
        self.mesh, self.layer_idx, self.hf_config = mesh_device, int(layer_idx), hf_config
        self.options = options or MoEBlockFfnOptions()
        self.routed_dtype = self.options.routed_weights_dtype or ttnn.bfloat4_b
        assert self.routed_dtype in _ROUTED_DTYPE_TAG, f"MoE block: {self.routed_dtype} routed experts (bfp4 or bfp8)"
        self._file_layer_idx = self.layer_idx if cache_layer_idx_override is None else int(cache_layer_idx_override)
        # (everything model-specific comes from the model's adapter: moe_impl.py)
        self.adapter = model_adapter(model_cfg)
        self.model_config = model_config_of(model_cfg)
        # Optional owner-sharded tensorbins for lazily projected host weights. The caller keys
        # them by conversion and placement, separately from the original checkpoint's cache.
        self.host_source_cache = host_source_cache
        self.dims, self.act = moe_block_dims(model_cfg)
        # Only the presence of a placement table changes the shared program. Its contents
        # are layer weights, so different permutations still share a single block.
        self._router_to_expert = (state_dict or {}).get("router_to_expert")
        if self._router_to_expert is not None:
            self.dims.router.remap_experts = True
        self.shared_act = getattr(self.model_config, "SHARED_EXPERT_ACTIVATION", self.act)
        self.words_slab = moe_block_words_slab(model_cfg)
        self.expert_cache = self._expert_cache(cache_path) if cache_path is not None else None
        state_dict = state_dict or {}
        experts = state_dict.get("routed_expert_weights")
        self._host_experts = None  # (the experts to upload from the host: only without a cache)
        if self.expert_cache is None:
            self._host_experts = experts
        elif experts is not None:
            # (written now and not kept, so _LazyLayers frees this layer's experts before it reads the next layer's:
            # holding every layer's took the host out of memory, #70244)
            total = self.expert_cache.experts_per_chip * len(RoutedExpertCache.PROJECTIONS)
            written = self.expert_cache.write_missing(experts)
            if written < total:
                logger.info(
                    f"MoE block layer {self.layer_idx}: {total - written} of {total} routed-expert files were already "
                    f"in {self.expert_cache.folder} and are used as they are, not the state dict's experts"
                )
        # (small next to the experts, and needed again for every head layout: kept)
        self.host_sd = {k: state_dict[k] for k in _NONROUTED_KEYS if state_dict.get(k) is not None}
        # (this layer's weights in the ops' layouts, made at the first call that needs them: each part kept by what its
        # layout depends on - _packing - so a block with another plan gets weights laid out for it)
        self._heads: dict = {}  # head packing key -> MoEHeadWeights
        self._routed_w: dict = {}  # routed packing key -> (gidx, w_gu, w_d)
        self._w_up = None  # (a latent model's tail W': its layout does not depend on the chunk)
        self._prepared: dict = {}  # (head key, routed key) -> MoEBlockWeights
        self._block_uses: set = set()  # (block key, its token): the cached blocks this layer uses (_BLOCK_USERS)
        self._by_block: dict = {}  # id(block) -> (block, its MoEBlockWeights): a call's lookup, no planning

    def _expert_cache(self, folder) -> RoutedExpertCache:
        return RoutedExpertCache(
            self.mesh,
            folder,
            self._file_layer_idx,
            self.dims.num_experts,
            sp_axis=self.options.sp_axis,
            dtype=self.routed_dtype,
        )

    def _block(self, chunk, forward_chunks: int = 1):
        validate_moe_block_capacity(forward_chunks)
        opts = self.options
        split_down_k = getattr(self.model_config, "ROUTED_EXPERT_SPLIT_DOWN_K", False)
        key = (
            id(self.mesh),
            chunk,
            int(forward_chunks),
            opts,
            id(self.model_config),
            self._router_to_expert is not None,
        )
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
            if opts.align_head_to_chunks and forward_chunks > 1:
                cfg.force_head_row_blocks = cfg.forward_chunks
            cfg.chunk_aligned = forward_chunks > 1
            if opts.combine_snap is not None:  # (else the config's default snap)
                cfg.combine_snap = opts.combine_snap
            # (the model's slab, the one its mesh opened L1_SMALL for: moe_impl.moe_block_words_slab)
            cfg.words_slab_bytes = self.words_slab
            dtypes = moe_block_utils.MoEDtypes()
            dtypes.routed_weights = self.routed_dtype
            t0 = time.time()
            res = moe_block_utils.MoEBlockResources(self.mesh, self.dims, cfg, dtypes)
            block = MoEBlock(
                self.mesh,
                res,
                dtypes=dtypes,
                max_tokens_per_expert=max(chunk, 256),
                # (the flat plan's own choices: the gate/up read pieces from its weight block's bytes, the sub-blocks
                # fitted into the combine's arena)
                layout=moe_block_utils.FlatLayoutOptions(
                    relu2_softcap=self.act == "relu2_softcap",
                    split_down_k=split_down_k,
                ),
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
        """Gather the layer's two or three routed matrices per expert from DRAM into the block's flat layout."""
        fw = flat_weights_module()
        R, C = tuple(self.mesh.shape)
        N, E = R * C, self.dims.num_experts
        epc, Hr, I = E // N, self.dims.routed_width, self.dims.routed_expert_hidden_dim
        lay = self._routed_layout(block)
        nongated = lay.get("nongated", False)
        if nongated and sources is None:
            raise ValueError("Non-gated routed experts require explicit up and down sources")
        key = (Hr, I, epc, self._routed_key(lay))  # (the face map is a function of the plan's packing fields)
        # (the layer's sources go to DRAM GATHER_EXPERTS local experts at a time and are freed after their gather:
        # all 3 epc of them next to the laid-out dest held one layer's routed weights twice - 65 MB a bank on K3, which
        # the last layer of an SC4 stage at 100 slots did not have)
        per = GATHER_EXPERTS
        t0 = time.time()
        batches, shapes = _FACE_MAPS.get((key, per), (None, None))
        if batches is None:
            maps = flat_face_map(Hr, I, epc, lay)
            NT = (Hr // 32) * (I // 32)
            batches = gather_batches(maps, NT, epc, per, nongated=nongated)
            shapes = fw.flat_weight_shapes(Hr, I, epc, lay)
            _FACE_MAPS[(key, per)] = (batches, shapes)
            del maps
            logger.info(
                f"MoE block gather: face maps in {time.time() - t0:.0f} s, {len(batches)} batches of {per} experts"
            )
        dst = {
            n: fw.uninitialized_bank_sharded(*shapes[n], lay["dram_banks"], self.routed_dtype, self.mesh)
            for n in ("w_gu", "w_d")
        }
        if sources is not None:
            source_label = "host weights"  # (no TtMoe cache, no checkpoint looked up)
        else:
            if self.expert_cache is None:
                assert self.adapter is not None, "MoE block: a model without an adapter gives its cache_path"
                folder = self.adapter.moe_block_routed_cache(tuple(self.mesh.shape), self.options.sp_axis)
                assert (
                    folder is not None
                ), f"MoE block: {type(self.adapter).__name__} gives its TtMoe cache as cache_path"
                self.expert_cache = self._expert_cache(folder)
            sources, source_label = self.expert_cache.load, self.expert_cache.folder
        for n in dst:
            pages = (int(dst[n].shape[-2]) // 32) * (int(dst[n].shape[-1]) // 32)
            got = sum(int(sub[n][0].numel()) for _, _, sub in batches)
            assert pages == got, f"{n}: {pages} pages, the face map {got}"
        t_load = t_gather = 0.0
        n_srcs = 0
        for e0, e1, sub in batches:
            t1 = time.time()
            srcs = sources(range(e0, e1))
            expected = (2 if nongated else 3) * (e1 - e0)
            if len(srcs) != expected:
                raise ValueError(f"Flat gather expected {expected} weight sources, got {len(srcs)}")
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
            f"in {len(batches)} batches ({source_label})"
        )
        return gidx, dst["w_gu"], dst["w_d"]

    def _host_sources(self, experts):
        """The state dict's routed experts as flat_gather's plain sources (RoutedExpertCache.load's layout): per local expert le
        and projection, chip n's expert n * epc + le transposed to [in, out], routed_dtype in DRAM - a batch of experts at a
        time, so the host holds one projection of every chip at once (not the layer packed)."""
        R, C = tuple(self.mesh.shape)
        N = R * C
        epc = self.dims.num_experts // N
        rw = self._host_experts
        E = self.dims.num_experts
        assert len(rw) == E, f"MoE block: {len(rw)} routed experts in the state dict, the model has {E}"
        same = N > 1 and all(rw[n * epc + i] is rw[i] for n in range(1, N) for i in range(epc))
        chips = to_mesh_order(list(range(N)), self.mesh.shape, self.options.sp_axis)
        projections = ("up_proj", "down_proj") if self.act == "relu2_softcap" else ("gate_proj", "up_proj", "down_proj")
        srcs = []
        for le in experts:
            for proj in projections:

                def prepare(_, le=le, proj=proj):
                    if same:
                        local = rw[le][proj].T.contiguous()
                        return local.reshape(1, 1, *local.shape)
                    return torch.stack([rw[n * epc + le][proj].T for n in chips]).unsqueeze(1).contiguous()

                kwargs = dict(
                    dtype=self.routed_dtype,
                    layout=ttnn.TILE_LAYOUT,
                    device=self.mesh,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    mesh_mapper=(
                        ttnn.ReplicateTensorToMesh(self.mesh) if same else ttnn.ShardTensorToMesh(self.mesh, dim=0)
                    ),
                )
                if self.host_source_cache is None:
                    srcs.append(ttnn.from_torch(prepare(None), **kwargs))
                    continue
                # All forward widths reuse the owner-sharded sources and apply their own gather plan.
                srcs.append(
                    ttnn.as_tensor(
                        None,
                        preprocess=prepare,
                        cache_file_name=self.host_source_cache / f"layer_{self.layer_idx}.local_{le}_{proj}",
                        cache_dump_mode=ttnn.DumpTensorMode.LOCAL,
                        **kwargs,
                    )
                )
        return srcs

    def _nonrouted_weights(self):
        """The router, shared expert and latent pair as float32 torch tensors (router weight / bias, shared gate / up /
        down, a latent MoE's latent down / up / norm): each from the state dict when it was given, else from the
        checkpoint (the adapter's moe_block_nonrouted_weights, which finds it by environment variable). router_bias:
        None for a router without a score correction bias.

        The router's rows follow the experts: the cache holds them in TtMoe's order (block_order_perm), the state
        dict's own are uploaded in checkpoint order."""
        g, s, lat = (self.host_sd.get(k) for k in _NONROUTED_KEYS)
        latent = self.dims.latent_dim is not None
        w = {}
        if g is None or s is None or (latent and lat is None):
            assert self.adapter is not None, (
                "MoE block: no gate_weights / shared_expert_weights / latent_weights in the state dict and no model "
                "adapter to read them from the checkpoint"
            )
            w = dict(self.adapter.moe_block_nonrouted_weights(self.layer_idx, self.hf_config))
            assert (
                not latent or lat is not None or "latent_down" in w
            ), "MoE block: a latent model without latent weights"
        if g is not None:
            bias = g.get("e_score_correction_bias")
            w["router_weight"] = g["weight"].float().contiguous()
            w["router_bias"] = None if bias is None else bias.float().contiguous()
        if s is not None:
            gate = None if self.shared_act == "relu2_softcap" else s["gate_proj"].float()
            w.update(gate=gate, up=s["up_proj"].float(), down=s["down_proj"].float())
        if latent and lat is not None:
            w.update(
                latent_down=lat["down_proj"].float(), latent_up=lat["up_proj"].float(), latent_norm=lat["norm"].float()
            )
        if self._host_experts is None:
            R, C = tuple(self.mesh.shape)
            perm = block_order_perm(self.mesh, self.dims.num_experts // (R * C), self.options.sp_axis)
            for k in ("router_weight", "router_bias"):
                if w.get(k) is not None:
                    w[k] = w[k][perm].contiguous()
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
        need_host = head is None or (self.dims.latent_dim is not None and w_up is None)
        fut, pool = None, None
        if need_host and self._host_experts is None:
            # (the checkpoint read + dequant on a thread while the routed experts' tensorbins load: ~9 s of a K3
            # layer's ~50 s hidden behind the NFS-bound reads)
            from concurrent.futures import ThreadPoolExecutor

            pool = ThreadPoolExecutor(max_workers=1)
            fut = pool.submit(self._nonrouted_weights)
        routed = self._routed_w.get(routed_key)
        if routed is None:
            routed = (
                self._routed(block, sources=self._host_sources)
                if self._host_experts is not None
                else self._routed(block)
            )
            self._routed_w[routed_key] = routed
        t1 = time.time()
        if need_host:
            w = fut.result() if fut is not None else self._nonrouted_weights()
            if pool is not None:
                pool.shutdown()
            w["router_bias"] = self._router_bias(w.get("router_bias"))
            host = lambda k: ttnn.from_torch(w[k], dtype=ttnn.float32)  # noqa: E731
            if head is None:
                placement = {} if self._router_to_expert is None else {"router_to_expert": self._router_to_expert}
                head = ttnn.experimental.moe_block.prepare_moe_head_weights(
                    host("gate") if w["gate"] is not None else None,
                    host("up"),
                    host("down"),
                    host("latent_down") if "latent_down" in w else None,
                    host("router_weight"),
                    host("router_bias"),
                    resources=res,
                    dtypes=block.dtypes,
                    accumulators=block.accumulators,
                    **placement,
                )
            if w_up is None and "latent_up" in w:
                w_up = ttnn.experimental.moe_block.prepare_moe_tail_weights(
                    host("latent_up"), host("latent_norm"), resources=res, row_blocks=block.row_blocks
                )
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
        *,
        shared_input=None,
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
        shared_tmp = None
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
                if shared_input is not None:
                    shared_input = shared_tmp = pad_activation(shared_input, required, consume=False)
        if shared_input is not None:
            span["shared_input"] = shared_input
        try:
            y = block(x, weights, **span)
        finally:
            if shared_tmp is not None:
                ttnn.deallocate(shared_tmp)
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
