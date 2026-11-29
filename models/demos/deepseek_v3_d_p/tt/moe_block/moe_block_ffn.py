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
from models.demos.deepseek_v3_d_p.tt.moe_block.flat_gather import (
    flat_face_map,
    flat_weights_module,
    gather,
    gather_batches,
)
from models.demos.deepseek_v3_d_p.tt.moe_block.moe_block import MoEBlock, MoEBlockWeights, sp_tp, to_mesh_order
from models.demos.deepseek_v3_d_p.tt.kimi_k3 import accuracy
from models.demos.deepseek_v3_d_p.tt.kimi_k3 import weight_override
from models.demos.deepseek_v3_d_p.tt.moe_impl import model_adapter, moe_block_dims, moe_block_words_slab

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
_FACE_MAPS: dict = {}  # ((H, I, E, layout), experts a batch) -> gather_batches of flat_face_map: the same every layer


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
    """A packed forward's MoE padding for the MoE block - TtMoe's PackedPadding (moe/tt_moe_gate_prefill.py) for the
    block, built once a forward and shared by every MoE layer. Eager: the forward's chunks (PrefillChunks, empty ones
    at the tail); traced: its metadata words on device (common/prefill/prefill_chunk.py forward_metadata_words - the
    runtime's persistent record, rewritten before every replay). The block's planner reads each chunk's real rows from
    them and skips the pad rows (a partial chunk's, ahead of a full one too); nothing else is built."""

    chunks: Optional[list] = None
    forward_metadata: Optional[ttnn.Tensor] = None

    def ffn_kwargs(self) -> dict:
        assert (self.chunks is None) != (self.forward_metadata is None), "MoEBlockPacking: chunks or forward_metadata"
        return dict(chunks=self.chunks) if self.chunks is not None else dict(forward_metadata=self.forward_metadata)

    def deallocate(self) -> None:  # (as PackedPadding's; the runtime owns forward_metadata)
        pass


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
    norm)."""
    R, C = tuple(mesh.shape)
    perm = block_order_perm(mesh, dims.num_experts // (R * C), sp_axis)
    w = adapter.moe_block_nonrouted_weights(layer_idx, hf_config)
    for k in ("router_weight", "router_bias"):
        w[k] = w[k][perm].contiguous()
    return w


_CACHE_LISTINGS: dict = {}  # cache dir -> {tensor name: tensorbin}: one directory listing a dir, not one glob a file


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
        # (a TtPrefillBlock state dict holding the MoE's host weights - gate_weights, shared_expert_weights,
        # routed_expert_weights, K3: latent_weights - as the synthetic-weight tests give TtMoe: the block's weights are
        # made from them, expert e on chip e // (E / N), instead of from the checkpoint and the TtMoe cache)
        self.host_sd = state_dict if state_dict and state_dict.get("routed_expert_weights") is not None else None
        # (everything model-specific comes from the model's adapter: moe_impl.py)
        self.adapter = model_adapter(model_cfg)
        self.dims, self.act = moe_block_dims(model_cfg)
        self.words_slab = moe_block_words_slab(model_cfg)
        # (this layer's weights in the ops' layouts, made at the first call that needs them: each part kept by what its
        # layout depends on - _packing - so a block with another plan gets weights laid out for it)
        self._heads: dict = {}  # head packing key -> MoEHeadWeights
        self._routed_w: dict = {}  # routed packing key -> (gidx, w_gu, w_d)
        self._w_up = None  # (a latent model's tail W': its layout does not depend on the chunk)
        self._prepared: dict = {}  # (head key, routed key) -> MoEBlockWeights
        self._block_uses: set = set()  # (block key, its token): the cached blocks this layer uses (_BLOCK_USERS)
        self._by_block: dict = {}  # id(block) -> (block, its MoEBlockWeights): a call's lookup, no planning

    def _block(self, chunk, forward_chunks: int = 1):
        opts = self.options
        key = (id(self.mesh), chunk, int(forward_chunks), opts) + self._acc_key()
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
            if opts.combine_snap is not None:  # (else the config's default snap)
                cfg.combine_snap = opts.combine_snap
            elif accuracy.fidelity():  # (K3_ACC_FIDELITY: no 2^-14 snap of the routed terms)
                # (K3_ACC_COMBINE_SNAP, on with K3_ACC=1: a snap q = 2^-24 instead of none - the terms are summed as an
                # int32 count of q, bit-identical in any order up to |sum| < 2^31 q (128 at 2^-24), so the combine is
                # deterministic; off: fp32 sums in arrival order)
                cfg.combine_snap = accuracy.combine_snap()
            # (the model's slab, the one its mesh opened L1_SMALL for: moe_impl.moe_block_words_slab)
            cfg.words_slab_bytes = self.words_slab
            dtypes = moe_block_utils.MoEDtypes()
            # (K3_ACC_* accuracy knobs, tt/kimi_k3/accuracy.py; production: the defaults)
            if accuracy.routed_bf8(self.layer_idx):
                dtypes.routed_weights = ttnn.bfloat8_b
            if accuracy.bf16_weights():
                dtypes.shared_weights = ttnn.bfloat16
            if accuracy.fidelity():
                dtypes.shared_fidelity = ttnn.MathFidelity.HiFi4
            if accuracy.routed_fidelity() is not None:
                dtypes.routed_fidelity = accuracy.routed_fidelity()
            t0 = time.time()
            res = moe_block_utils.MoEBlockResources(self.mesh, self.dims, cfg, dtypes)
            block = MoEBlock(
                self.mesh,
                res,
                dtypes=dtypes,
                max_tokens_per_expert=max(chunk, 256),
                # (the flat plan's own choices: the gate/up read pieces from its weight block's bytes, the sub-blocks
                # fitted into the combine's arena)
                layout=moe_block_utils.FlatLayoutOptions(x_bf16=accuracy.fidelity(), h_bf16=accuracy.fidelity()),
                combine=_combine_config(opts),
                tail_dtype=ttnn.bfloat16 if accuracy.bf16_weights() else None,
                tail_fidelity=ttnn.MathFidelity.HiFi4 if accuracy.fidelity() else None,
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

    # The flat plan's fields the routed experts' layout is made from (flat_weight_regions / flat_weight_shapes: the
    # gate/up weight slots and their column groups, the down cores' columns and bank rotation, the banks).
    _ROUTED_PACKING = (
        "dram_banks",
        "gate_up_weight_slots",
        "column_groups_per_weight_slot",
        "gate_up_pairs_per_core",
        "units_per_core",
        "gate_up_k_blocks",
        "down_core_count",
        "down_columns_per_core",
        "down_first_columns",
        "down_weight_region_tiles",
    )

    def _routed_layout(self, block) -> dict:
        """The flat plan (as_dict) the block's routed experts are laid out for."""
        R, C = tuple(self.mesh.shape)
        N, E = R * C, self.dims.num_experts
        kw = block.expert_kw
        return moe_block_utils.flat_routed_expert_plan(
            self.mesh,
            self.dims.routed_width,
            self.dims.routed_expert_hidden_dim,
            E // N,
            E,
            kw["max_tokens_per_expert"],
            weights_bf8=accuracy.routed_bf8(self.layer_idx),
            pin=1,
            layout=kw["layout"],
        ).as_dict()

    def _packing(self, block) -> tuple:
        """(head key, routed key): what this layer's prepared weights' layouts depend on, for the block. The chunk picks
        the block's plans, so two blocks may need differently packed weights:
        * the head's (prepare_moe_head_weights): its planned layout's GX x GY matmul cores (the regions, GY K blocks
          dealt round-robin over a column's cores), MT (the gate / up and down pass widths) and K step KB (the blocks'
          K rows), and the shared expert's weight dtype - not NCH or NIT (row chunks / router iterations);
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
        flat = self._routed_layout(block)
        routed = tuple(
            (k, tuple(v) if isinstance(v, (list, tuple)) else v) for k in self._ROUTED_PACKING for v in [flat.get(k)]
        ) + (
            ("bf8", accuracy.routed_bf8(self.layer_idx)),
        )  # (the weights' dtype is part of their layout)
        return head, routed

    def _acc_key(self) -> tuple:
        """What the K3_ACC_* knobs change in a block (its dtypes, fidelity, x / h formats): () in production."""
        if not accuracy.any_on():
            return ()
        return (accuracy.routed_bf8(self.layer_idx), accuracy.bf16_weights(), accuracy.fidelity(),
                str(accuracy.routed_fidelity()))

    def _routed(self, block, sources=None):
        """This layer's flat expert tensors (gidx, w_gu, w_d), laid out on the device from TtMoe's bfp4 cache - or from
        sources(experts): the same plain sources (s = le * 3 + gate / up / down, [1, 1, in, out] bfp4 a chip, DRAM) made
        some other way (_host_sources)."""
        fw = flat_weights_module()
        R, C = tuple(self.mesh.shape)
        N, E = R * C, self.dims.num_experts
        epc, Hr, I = E // N, self.dims.routed_width, self.dims.routed_expert_hidden_dim
        kw = block.expert_kw
        lay = self._routed_layout(block)
        lo = kw["layout"]
        key = (Hr, I, epc, tuple(lo.key()), kw["max_tokens_per_expert"])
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
        bf8 = accuracy.routed_bf8(self.layer_idx)
        dst = {
            n: fw.uninitialized_bank_sharded(
                *shapes[n], lay["dram_banks"], ttnn.bfloat8_b if bf8 else ttnn.bfloat4_b, self.mesh
            )
            for n in ("w_gu", "w_d")
        }
        if (
            sources is None
            and weight_override.active() is not None
            and weight_override.active().has_experts(self.layer_idx)
        ):  # (K3_WEIGHT_OVERRIDE_DIR: the layer's GPTQ carriers, at the dtype the knobs give the layer)
            sources = self._override_sources
        if sources is None and bf8:  # (K3_ACC_ROUTED_BF8: from the bf16 checkpoint, not the bfp4 TtMoe cache)
            sources = self._checkpoint_bf8_sources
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

    def _override_sources(self, experts):
        """K3_WEIGHT_OVERRIDE_DIR (tt/kimi_k3/weight_override.py): _checkpoint_bf8_sources' layout with the override's
        carriers (bf4 grid) in place of the checkpoint's experts, bfp4 as production packs them, or bfp8 where
        K3_ACC_ROUTED_BF8 covers the layer (the same values: a bf4-grid block is exact in bf8)."""
        dtype = ttnn.bfloat8_b if accuracy.routed_bf8(self.layer_idx) else ttnn.bfloat4_b
        return self._checkpoint_bf8_sources(experts, dtype=dtype)

    def _checkpoint_bf8_sources(self, experts, dtype=None):
        """K3_ACC_ROUTED_BF8 (tt/kimi_k3/accuracy.py): the routed experts as bfp8 flat_gather sources (device_sources'
        layout) read from the bf16-dequantized checkpoint (adapter.moe_block_checkpoint). Block expert b on block chip
        b // epc is checkpoint expert block_order_perm[b] - the same placement as TtMoe's cache, so the gate rows
        host_weights permutes still address them. `dtype` (default bfp8) and, under K3_WEIGHT_OVERRIDE_DIR, an
        overridden expert's carrier in place of the checkpoint's (_override_sources)."""
        import json

        from safetensors import safe_open

        R, C = tuple(self.mesh.shape)
        N = R * C
        epc = self.dims.num_experts // N
        if not hasattr(self, "_bf8_src"):
            ckpt = Path(self.adapter.moe_block_checkpoint())
            wm = json.loads((ckpt / "model.safetensors.index.json").read_text())["weight_map"]
            root = "language_model.model." if any(k.startswith("language_model.model.") for k in wm) else "model."
            self._bf8_src = (ckpt, wm, root, block_order_perm(self.mesh, epc, self.options.sp_axis), {})
        ckpt, wm, root, perm, handles = self._bf8_src

        def get(e, w):
            key = f"{root}layers.{self.layer_idx}.block_sparse_moe.experts.{int(e)}.{w}.weight"
            override = weight_override.lookup(key)
            if override is not None:
                return override
            name = wm[key]
            if name not in handles:
                handles[name] = safe_open(str(ckpt / name), framework="pt", device="cpu")
            return handles[name].get_tensor(key)

        chips = to_mesh_order(list(range(N)), self.mesh.shape, self.options.sp_axis)  # (device order)
        srcs = []
        for le in experts:
            for w in ("w1", "w3", "w2"):  # gate, up, down ([out, in] -> [in, out])
                x = torch.stack([get(perm[n * epc + le], w).T for n in chips]).unsqueeze(1).contiguous()
                srcs.append(
                    ttnn.from_torch(
                        x,
                        dtype=dtype or ttnn.bfloat8_b,
                        layout=ttnn.TILE_LAYOUT,
                        device=self.mesh,
                        memory_config=ttnn.DRAM_MEMORY_CONFIG,
                        mesh_mapper=ttnn.ShardTensorToMesh(self.mesh, dim=0),
                    )
                )
                del x
        return srcs

    def _host_sd_weights(self):
        """The non-routed weights from the state dict (the model's expert order: no permutation), as host_weights."""
        sd = self.host_sd
        g, s = sd["gate_weights"], sd["shared_expert_weights"]
        w = {
            "router_weight": g["weight"].float().contiguous(),
            "router_bias": g["e_score_correction_bias"].float().contiguous(),
            "gate": s["gate_proj"].float(),
            "up": s["up_proj"].float(),
            "down": s["down_proj"].float(),
        }
        lat = sd.get("latent_weights")
        if self.dims.latent_dim is not None:
            assert lat is not None, "MoE block: a latent model's state dict without latent_weights"
            w.update(
                latent_down=lat["down_proj"].float(), latent_up=lat["up_proj"].float(), latent_norm=lat["norm"].float()
            )
        return w

    def _weights(self, block):
        """This layer's MoEBlockWeights for the block: each part laid out for the block's plans (_packing) - made for
        the first block that needs that layout, reused by every block with the same one."""
        with weight_override.building(
            self.layer_idx
        ):  # (K3_WEIGHT_OVERRIDE_VERIFY: check the conversions; else nothing)
            return self._weights_for(block)

    def _weights_for(self, block):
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
            host = lambda k: ttnn.from_torch(w[k], dtype=ttnn.float32)  # noqa: E731
            ov = weight_override.active()
            if ov is not None and ov.verify and weight_override.has_layer(self.layer_idx):
                # (the head / tail ops pack these fp32 inputs themselves, block max + RNE along HF-out, as ttnn's packer:
                # check that packing them is the identity, the tail's input being latent up with its norm folded)
                packed = ttnn.bfloat16 if accuracy.bf16_weights() else ttnn.bfloat8_b
                for k in ("gate", "up", "down", "latent_down"):
                    if k in w:
                        ov.check(f"moe head {k}", w[k].T, packed)
                if "latent_up" in w:
                    ov.check("moe tail latent_up x norm", (w["latent_up"] * w["latent_norm"][None, :]).T, packed)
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
            if w_up is None and "latent_up" in w:
                w_up = ttnn.experimental.moe_block.prepare_moe_tail_weights(
                    host("latent_up"),
                    host("latent_norm"),
                    resources=res,
                    row_blocks=block.row_blocks,
                    dtype=block.tail_dtype,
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
    ):
        """x: ffn_norm's [1, 1, S/SP, H/TP]. The padding as TtMoe takes it (main's one-chunk contract): actual_isl None
        - every row real; else the chunk's real tokens, from actual_start (None: 0) - eager, host-written words - or,
        on the traced path, metadata = main's (slot_id, actual_start, actual_end) device tensors (read on device every
        call; actual_isl then only turns padding awareness on, as in TtMoe). A packed forward (common/prefill/
        prefill_chunk.py: forward_chunks chunks back to back on each SP chip): forward_metadata = the forward's metadata
        words as one uint32 device tensor (traceable), or chunks = its PrefillChunks (eager); forward_chunks defaults to
        len(chunks), else 1. Padding tokens are not routed, dispatched or computed by the routed experts; the shared
        expert and the tail skip the row tiles holding none (MoEBlock.__call__)."""
        R = sp_tp(self.mesh.shape, self.options.sp_axis)[0]  # (SP: the token shards)
        F = int(forward_chunks) if forward_chunks is not None else (len(chunks) if chunks is not None else 1)
        block = self._block(int(x.shape[-2]) * R, F)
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
        from models.demos.deepseek_v3_d_p.tt.kimi_k3 import capture

        cap = capture.CAPTURE
        if cap is not None:
            cap.moe_layer = self.layer_idx
        y = block(x, weights, **span)
        if cap is not None:  # (the GPTQ teacher capture: routing, dispatch rows, combine output, shared_down_in)
            cap.moe(self, block, x)
            cap.moe_layer = None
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
