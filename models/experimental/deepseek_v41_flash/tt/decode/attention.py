# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1-Flash decode attention.

V4.1 keeps V4-Flash's block -- q_a -> q_b, shared-KV MQA over a ``sliding_window`` ring, the
attention sink, inverse RoPE on the output and the grouped o_a -> o_b -- and replaces its
compressed path:

* ``compress_ratios[i]`` is 0 (ring only), 2 (softmax-gated pooling of 2 tokens) or 1
  (one latent per token). Only ``kv_source_layer_ids`` compress; later layers read the
  last source's compressed KV.
* The index key is ``k_norm(wk(latent))``, from the source's pre-RoPE latent.
* ``index_source_layer_ids`` score those keys and keep the top ``index_topk`` rows; later
  layers reuse that selection.
* Past ``candidate_topk_blocks * candidate_block_size`` keys, the select is two-level. The
  ``candidate_source_layer_id`` keeps its best ``candidate_topk_blocks`` blocks of
  ``candidate_block_size`` keys (each scored by its best key, the newest block always kept);
  the later index sources select only among those blocks' keys, which
  ``build_candidate_pool`` copies into a pool. Below that every block is kept, so the plain
  select gives the same rows.
* q_b's per-head RMSNorm is gone.

A compressed layer attends ``[its ring | the selected rows]``. The selected rows are
gathered by ``fused_lightning_select_kv`` into a buffer every layer of the group shares,
so in each step the layers have to run in order. Compressed layers decode one user.

The selected rows sit in a tiled ``[ring | selected]`` buffer the group shares (``sel_tile``),
refreshed only by a select. A single-row step's SDPA (``flash_mqa_decode``) reads the layer's ring
(its session's slot of it) and ``sel_tile``'s selected rows as two segments, or, while the select keeps
every entry, the session's ``dense_kv`` rows in place; a multi-row step first copies the ring over rows
``[0, window)``.

``decode`` with ``S > 1`` steps ``S`` consecutive positions of one session at once (DSpark's
parallel verify, ``DSPARK_PARALLEL_VERIFY.md``), equal to ``S`` single-row ``decode`` steps.
"""

import os

import torch
import ttnn

from models.experimental.deepseek_v4_flash.tt.common import (
    CCL_TOPOLOGY,
    _HIFI4,
    _HIFI4_SDPA,
    _MASK_NEG,
    SINGLE_USER_TILE,
    DeepSeekV4Module,
    _profile,
    _region,
    width_sharded_l1_config,
)
from models.experimental.deepseek_v4_flash.tt.decode.attention import (
    CSA_INDEX_BLOCK_SIZE,
    _StaticLayerCache,
    _apply_rope,
    _decode_activation,
    _index_key_pool,
    _interleaved_rotate_matrix,
    _one_row_per_user,
    _pack_tokens,
    _packed_users,
    _sdpa_decode_output_config,
    _tp_cluster_axis,
    _update_cache_at,
    make_rope_table,
)
from models.experimental.deepseek_v4_flash.tt.decode.attention_csa import DeepSeekV4Indexer, _scale_linear_weight
from models.experimental.deepseek_v4_flash.tt.decode.decode_prefetch import (
    check_decode_layout,
    ring_prefetch,
)
from models.experimental.deepseek_v4_flash.tt.layers import (
    BatchedLinearDecode,
    DeepSeekV4RMSNorm,
    Linear,
    LinearDecode,
    _core_grid_contains,
    _receiver_cores_in_order,
    _slab_bytes,
    fused_rms_norm_gamma_memory_config,
)
from models.experimental.deepseek_v4_flash.tt.system_config import active_system_config
from models.experimental.deepseek_v4_flash.tt.weight_cache import _as_cache, _load_weight

from .decode_prefetch import FUSED_KV_RING, FUSED_Q_A_RING, make_prefetch_buffers, prefetch_rings

DECODE_LAYOUTS = {
    # 8 cores: q_a's N is 40 tiles, and the full-width cut needs a core count dividing both it and the 8 DRAM banks.
    "q_a_proj": {"K": 5120, "N": 1280, "n_blocks": 8},
    "q_b_proj": {"K": 1280, "N": 32768, "n_blocks": 64},
    "kv_proj": {"K": 5120, "N": 512, "n_blocks": 16},
    "o_b_proj": {"K": 8192, "N": 5120},
    # Same cut as kv, so all three read the one decode all-gather replica.
    "compressor.wkv": {"K": 5120, "N": 512, "n_blocks": 16},
    "compressor.wgate": {"K": 5120, "N": 512, "n_blocks": 16},
    # Same 8x8 rectangle as q_b, so it reads the q_a replica q_b already holds.
    "indexer.wq_b": {"K": 1280, "N": 4096, "n_blocks": 64},
    "indexer.weights_proj": {"K": 5120, "N": 32, "n_blocks": 1},
}
# The scoring select's DRAM-weight matmuls (unfused q_a, the indexer's weights_proj) read a per-core slab larger
# than this through two K-block pages instead of whole: whole, q_a's ~450 KiB slab clashes with the persistent L1 a
# verify-block model holds (the 4-row MoE partials, the Engram block gates). 0: read whole.
_SELECT_DRAM_STREAM_BYTES = int(os.environ.get("DEEPSEEK_V41_SELECT_DRAM_STREAM_BYTES", str(128 * 1024)))
# The indexer's weights_proj (K = 5120, N = 32) as ``matmul_decode_large_k`` on at most this many cores of the
# unfused tokens replica's grid (which the fused path's 12x10 replica contains): each core multiplies its K-slice of
# its own replica by its slab of the weight, held in L1 (320 KiB / cores), and the partials are summed up a fan-in-4
# tree onto the first core. The most of 40, 20, 16, 10, 8 cores (an even tile count each) that fit. ``0``: one
# ``matmul_decode`` core reading the whole weight from DRAM (Nov 26: 7.8 us).
WEIGHTS_PROJ_LARGE_K_CORES = int(os.environ.get("DEEPSEEK_V41_WEIGHTS_PROJ_LARGE_K_CORES", "40"))
# A one-row step without a scoring select runs q, kv and ring write as one ``attention_qkv_decode``
# (``DEEPSEEK_V41_FUSED_QKV=0``: q_a, q_b, kv, their RoPE and the ring write as separate ops).
_FUSED_QKV = os.environ.get("DEEPSEEK_V41_FUSED_QKV", "1") not in ("0", "", "false", "False")
# A scoring select's one-row step runs attention_qkv_decode too, which also hands the indexer the gathered q_a * gamma
# replica (``q_a_output``) its wq_b reads. That row lacks q_a's RMSNorm 1 / rms scale, a positive per-token scalar the
# indexer's top-k is invariant to (score = sum_h w_h relu(q_h . k), positively homogeneous in q). The selection can
# still differ from the scaled query's at bfloat16 near-ties. ``DEEPSEEK_V41_FUSED_SELECT_QKV=0``: such a step runs
# q_a, q_b, kv, their RoPE and the ring write as separate ops.
FUSED_SELECT_QKV = os.environ.get("DEEPSEEK_V41_FUSED_SELECT_QKV", "1") not in ("0", "", "false", "False")


# A one-row select hands fused_lightning_select_kv its query and head-weight replicas as one all_gather_for_matmul
# each (a [1, Hi * D] row is the [Hi, D] replica's bytes), not reshape / repeat / reshard (``_replicate_heads``).
# ``DEEPSEEK_V41_GATHER_SELECT_HEADS=0``: always ``_replicate_heads``.
GATHER_SELECT_HEADS = os.environ.get("DEEPSEEK_V41_GATHER_SELECT_HEADS", "1") not in ("0", "", "false", "False")

# A B=4 batch step with as many rows as TP ranks splits its selects by row: rank r selects row r's session (one
# one-row select, query_row_tensor = the rank), the ranks all-gather their candidates pages (the selected kv_cache
# rows) and merge_select_kv gathers every row's rows on every rank. ``DEEPSEEK_V41_ROW_SPLIT_SELECT=0``: every rank
# selects every row (one one-row select per row).
ROW_SPLIT_SELECT = os.environ.get("DEEPSEEK_V41_ROW_SPLIT_SELECT", "1") not in ("0", "", "false", "False")


def fused_qkv_step(select: bool, dense: bool) -> bool:
    """Whether a one-row step with this ``select`` / ``dense`` runs attention_qkv_decode (where the layer can)."""
    return not select or dense or FUSED_SELECT_QKV


# Up to ``index_topk`` entries the select keeps every entry, so a one-row step attends the session's entries
# in ``dense_kv`` instead of scoring them (``DEEPSEEK_V41_DENSE_SELECT=0``: always score).
DENSE_SELECT = os.environ.get("DEEPSEEK_V41_DENSE_SELECT", "1") not in ("0", "", "false", "False")
# The compressor's wkv / wgate as one bfloat8_b projection split by column over the TP ranks (each rank its
# Dh / TP kv and gate columns at full K), whose rows one all-gather assembles; a one-row step through
# attention_qkv_decode computes those columns on its q_b cores. ``DEEPSEEK_V41_COLUMN_COMPRESSOR=0``: two
# bfloat16 row-parallel projections and their all-reduces.
COLUMN_COMPRESSOR = os.environ.get("DEEPSEEK_V41_COLUMN_COMPRESSOR", "1") not in ("0", "", "false", "False")
# A pooling step's compress_pool_decode also writes the closed group's index key, comp_kv and dense_kv rows
# (``DEEPSEEK_V41_FUSED_POOL_WRITES=0``: index_wk, k_norm, RoPE and paged_update_cache as separate ops).
FUSED_POOL_WRITES = os.environ.get("DEEPSEEK_V41_FUSED_POOL_WRITES", "1") not in ("0", "", "false", "False")
# o_b's all-reduce sends each reducer core's faces as one fabric packet, and the fabric is packet-rate bound at
# these sizes (a line's middle links also forward their neighbours' packets). Up to ``_OB_ALLREDUCE_PACKET_BYTES``
# a packet halves the packets and the reducer cores at TP4 wherever L1_SMALL holds the larger scratch, else the op
# falls back to smaller ones (``DEEPSEEK_V41_OB_ALLREDUCE_PACKETS=0``: the op's default 320 B packets).
OB_ALLREDUCE_PACKETS = os.environ.get("DEEPSEEK_V41_OB_ALLREDUCE_PACKETS", "1") not in ("0", "", "false", "False")
_OB_ALLREDUCE_PACKET_BYTES = 640
# A pooled one-row compressor step hands compress_pool_decode the TP-gathered [rank: kv | gate] row to read in
# place (``kv_gate_interleave``), not split by reshape / slice ops. ``DEEPSEEK_V41_COMP_INTERLEAVED_POOL=0``: split.
COMP_INTERLEAVED_POOL = os.environ.get("DEEPSEEK_V41_COMP_INTERLEAVED_POOL", "1") not in ("0", "", "false", "False")
# A one-row step of a model with several session slots (``win_offset``) pools through compress_pool_decode too,
# pairing its row with the session's window row of pos - 1 (``prev_slot``), as a session's only slot does.
# ``DEEPSEEK_V41_SLOTTED_FUSED_POOL=0``: such a step copies its slot's window out and pools with separate ops.
SLOTTED_FUSED_POOL = os.environ.get("DEEPSEEK_V41_SLOTTED_FUSED_POOL", "1") not in ("0", "", "false", "False")
# attention_qkv_decode's core roles on the 12x10 grid: the tokens replica covers it, q_a's 40 and kv's 16
# cores hold one output tile and one [K, 32] weight slab each.
_FUSED_QKV_GRID = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(11, 9))})
_FUSED_Q_A_CORES = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(8, 0), ttnn.CoreCoord(11, 9))})
_FUSED_KV_CORES = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 8), ttnn.CoreCoord(7, 9))})
_FUSED_Q_B_CORES = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 7))})
# ``fused_lightning_select_kv`` scores ``(cur_pos + 1) // 4`` keys whatever the ratio.
_SELECT_KV_RATE = 4
# ``flash_mqa_decode``: more S-blocks or 128-row chunks measured no faster; HiFi2 matches HiFi4's PCC.
_FLASH_MQA_K_CHUNK = 64
_FLASH_MQA_S_BLOCKS = 8
# A compressed layer's verify block spreads its ring + dense rows over more S-blocks.
_FLASH_MQA_S_BLOCKS_BLOCK = 12
_FLASH_MQA_COMPUTE = ttnn.WormholeComputeKernelConfig(
    math_fidelity=ttnn.MathFidelity.HiFi2,
    math_approx_mode=False,
    fp32_dest_acc_en=False,
    packer_l1_acc=False,
)
# A key-split select (``num_parts`` select, ``all_gather``, ``merge_select_kv``) has a fixed cost of
# its own and loses below ~45k keys (~31k for the candidate source): the step crossovers. A caller that
# fixes the split per layer (``DeepSeekV41Indexer.split_keys``) splits only when its maximum key count is
# past where the split wins averaged over a run from position 0; the traced decode picks it per position.
KEY_SPLIT_MIN_KEYS = 80 * 1024
CANDIDATE_SOURCE_KEY_SPLIT_MIN_KEYS = 48 * 1024
KEY_SPLIT_CROSSOVER_KEYS = 45 * 1024
CANDIDATE_SOURCE_KEY_SPLIT_CROSSOVER_KEYS = 31 * 1024


def _fold_input_gain(weight, gain):
    """``weight`` ``[N, K]`` (or a thunk) with the RMSNorm gain ``gain`` ``[K]`` (or a thunk) folded into its
    input dim, as a thunk: ``x @ fold.T == (x * gain) @ weight.T``. ``gain=None`` returns ``weight``."""
    if gain is None:
        return weight

    def folded():
        w = weight() if callable(weight) else weight
        g = gain() if callable(gain) else gain
        return w * g.reshape(1, -1).to(w.dtype)

    return folded


def _l1_sharded(x: ttnn.Tensor) -> ttnn.Tensor:
    """``x`` as all_gather_for_matmul takes it: as is when it is sharded in L1, else its ``[rows, W]`` in one core's
    L1 (HEIGHT_SHARDED on core (0, 0); ``x`` is deallocated)."""
    mem = x.memory_config()
    if mem.is_sharded() and mem.buffer_type == ttnn.BufferType.L1:
        return x
    width = x.shape[-1]
    rows = 1
    for dim in list(x.shape)[:-1]:
        rows *= dim
    sharded = ttnn.to_memory_config(
        x,
        ttnn.create_sharded_memory_config(
            (rows, width),
            core_grid=ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))}),
            strategy=ttnn.ShardStrategy.HEIGHT,
            orientation=ttnn.ShardOrientation.ROW_MAJOR,
            use_height_and_width_as_shard_shape=True,
        ),
    )
    ttnn.deallocate(x)
    return sharded


def _rope_tail(x: ttnn.Tensor, cos: ttnn.Tensor, sin: ttnn.Tensor, rot: ttnn.Tensor) -> ttnn.Tensor:
    """Interleaved RoPE on the trailing ``Rd`` columns of every row of ``x`` ``[1, 1, R, W]`` (TILE).

    ``cos`` / ``sin`` are ``[1, 1, R, Rd]`` (one position per row); passing ``-sin`` undoes the rotation.
    ``fused_partial_rope`` takes a per-row table only for TILE input it can shard, so rows at different
    positions go through this instead.
    """
    r, w = x.shape[2], x.shape[3]
    rd = rot.shape[-1]
    nope = ttnn.slice(x, [0, 0, 0, 0], [1, 1, r, w - rd])
    tail = ttnn.slice(x, [0, 0, 0, w - rd], [1, 1, r, w])
    rotated = ttnn.matmul(tail, rot, compute_kernel_config=_HIFI4)
    tail = ttnn.add(ttnn.multiply(tail, cos), ttnn.multiply(rotated, sin))
    return ttnn.concat([nope, tail], dim=-1)


class DeepSeekV41Indexer(DeepSeekV4Indexer):
    """V4's :meth:`~DeepSeekV4Indexer.select_kv` over the index keys a kv source writes.

    V4.1 derives its keys from the attention compressor's latent, so only the query
    projection and the head weights live here, ``1/sqrt(index_head_dim * index_n_heads)``
    folded into the latter.

    Layer ``layer_idx`` is the candidate source when it is ``candidate_source_layer_id``, and a
    candidate consumer when it comes after it.

    ``tp_size > 1`` (a 1xTP ``device``) splits the select's keys over the ranks: each scores its
    contiguous share of the key blocks and keeps its own top-k (and, as the candidate source, its
    best candidate blocks); ``all_gather`` and ``merge_select_kv`` then give every rank the unsplit
    selection. The projections, caches and the merged rows stay replicated. ``split_keys`` turns the
    split off (every rank then scores every key); set it before compiling, e.g. from
    :func:`key_split_layers`. :meth:`select_kv`'s ``split_keys`` overrides it for one call.

    ``tokens_grid`` is where the decode all-gather replica of the tokens sits (the attention's
    :meth:`~DeepSeekV41Attention._decode_activation_grid`): ``weights_proj`` reads its one slab onto the
    first core of it, so it reads the replica in place. ``None`` keeps it on core (0, 0).

    ``input_gain`` (the decoder's input RMSNorm gain) is folded into ``weights_proj``, which then reads the
    tokens without it (see :class:`DeepSeekV41Attention`). The scores are linear in the head weights, so a
    token's missing ``1 / rms`` scales its scores alike and leaves the top-k as it was.
    """

    def __init__(
        self,
        config,
        layer_idx: int,
        weights: dict,
        device,
        rot,
        cache,
        weight_dtype,
        tp_size: int = 1,
        tokens_grid: ttnn.CoreRangeSet | None = None,
        input_gain=None,
    ):
        self.device = device
        self.tp_size = tp_size
        self.split_keys = tp_size > 1
        # The most keys an unsplit select over this layer's own page table scores (0: as many as the table
        # addresses): set by the model from where the layer switches to the key split or the candidate pool, it
        # sizes the select's per-core buffers by that instead of by the whole context.
        self.unsplit_max_keys = 0
        self.cluster_axis = _tp_cluster_axis(device) if tp_size > 1 else None
        # Rank r scores part r: a trace runs one program on every rank, so the part is read on device.
        self.part_index = (
            ttnn.from_torch(
                torch.arange(tp_size, dtype=torch.int32),
                dtype=ttnn.int32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=ttnn.ShardTensorToMesh(device, dim=0),
            )
            if tp_size > 1
            else None
        )
        self.rot = rot
        self.rope_dim = config.qk_rope_head_dim
        self.head_dim = config.index_head_dim
        self.num_heads = config.index_n_heads
        self.index_topk = config.index_topk
        self.sliding_window = config.sliding_window
        self.is_candidate_source = layer_idx == config.candidate_source_layer_id
        self.uses_candidates = 0 <= config.candidate_source_layer_id < layer_idx
        self.candidate_topk_blocks = config.candidate_topk_blocks
        self.candidate_block_size = config.candidate_block_size
        folded = (self.head_dim * self.num_heads) ** -0.5
        self.q_b_proj = LinearDecode(
            weights["indexer.wq_b.weight"],
            device,
            cache.file("indexer.wq_b"),
            dtype=weight_dtype,
            **DECODE_LAYOUTS["indexer.wq_b"],
            rectangle_b_grid=True,
            use_rm_hs=True,
            dram_sharded_weight=True,
        )
        first_token_core = None if tokens_grid is None else tokens_grid.bounding_box().start
        self.weights_proj = LinearDecode(
            _scale_linear_weight(_fold_input_gain(weights["indexer.weights_proj.weight"], input_gain), folded),
            device,
            cache.file("indexer.weights_proj" + (".gfold" if input_gain is not None else "")),
            dtype=ttnn.bfloat16,
            **DECODE_LAYOUTS["indexer.weights_proj"],
            rectangle_b_grid=True,
            use_rm_hs=True,
            dram_sharded_weight=True,
            b_core_grid=(
                None
                if first_token_core is None
                else ttnn.CoreRangeSet({ttnn.CoreRange(first_token_core, first_token_core)})
            ),
        )
        # Only the scoring select runs the indexer's projections.
        self.q_b_proj.set_dram_stream(_SELECT_DRAM_STREAM_BYTES)
        self.weights_proj.set_dram_stream(_SELECT_DRAM_STREAM_BYTES)
        self.weights_proj_l1 = self._large_k_weights_proj(tokens_grid)
        # Identity gains (gain=2^20 with eps=2^40) for sharded_rmsnorm's row-block untile of (T, 32) TILE outputs.
        untile_gain = float(1 << 20)
        self._untile_q_gain = ttnn.from_torch(
            torch.full((1, 1, 1, self.num_heads * self.head_dim), untile_gain, dtype=torch.bfloat16),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        self._untile_w_gain = ttnn.from_torch(
            torch.full((1, 1, 1, self.num_heads), untile_gain, dtype=torch.bfloat16),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

    def _large_k_weights_proj(self, tokens_grid: ttnn.CoreRangeSet | None) -> ttnn.Tensor | None:
        """``weights_proj``'s ``[K, N]`` weight HEIGHT_SHARDED in L1 over the first cores of ``tokens_grid``
        (row-major; see :data:`WEIGHTS_PROJ_LARGE_K_CORES`), one ``[K / cores, N]`` slab a core, for
        :meth:`_head_weights`; ``None`` when off or no count fits."""
        if WEIGHTS_PROJ_LARGE_K_CORES <= 0 or tokens_grid is None:
            return None
        weight = self.weights_proj.weight
        k, n = weight.shape[-2], weight.shape[-1]
        fits = [
            c
            for c in (40, 20, 16, 10, 8)
            if c <= min(WEIGHTS_PROJ_LARGE_K_CORES, tokens_grid.num_cores()) and k % (2 * c * ttnn.TILE_SIZE) == 0
        ]
        if not fits or n % ttnn.TILE_SIZE:
            return None
        cores = fits[0]
        start = _receiver_cores_in_order(tokens_grid)[0]
        grid = ttnn.num_cores_to_corerangeset_in_subcoregrids(start, cores, tokens_grid, row_wise=True)
        mem = ttnn.create_sharded_memory_config(
            (k // cores, n),
            core_grid=grid,
            strategy=ttnn.ShardStrategy.HEIGHT,
            orientation=ttnn.ShardOrientation.ROW_MAJOR,
            use_height_and_width_as_shard_shape=True,
        )
        # The DRAM weight is the logical [K, N] (one N block: no column reorder), whatever its ND sharding.
        dram = ttnn.to_memory_config(weight, ttnn.DRAM_MEMORY_CONFIG)
        l1 = ttnn.to_memory_config(dram, mem)
        if dram.buffer_address() != weight.buffer_address():
            ttnn.deallocate(dram)
        return l1

    def _head_weights(self, tokens: ttnn.Tensor) -> ttnn.Tensor:
        """``weights_proj(tokens)`` ``[M, Hi]``: with :attr:`weights_proj_l1`, ``matmul_decode_large_k`` straight off
        a tokens replica holding its cores (ROW_MAJOR WIDTH_SHARDED on the first of them), else ``matmul_decode``."""
        w = self.weights_proj_l1
        if w is not None and self._large_k_reads(tokens, w):
            return ttnn.experimental.matmul_decode_large_k(tokens, w, reduce_fan_in=4)
        return self.weights_proj(_decode_activation(self.weights_proj, tokens))

    @staticmethod
    def _large_k_reads(tokens: ttnn.Tensor, w: ttnn.Tensor) -> bool:
        """``tokens`` is a ROW_MAJOR (or 1x32-tiled) bfloat16 HEIGHT_SHARDED L1 ``[M, K]`` replica on ``w``'s cores."""
        mem = tokens.memory_config()
        if mem.memory_layout != ttnn.TensorMemoryLayout.HEIGHT_SHARDED or mem.buffer_type != ttnn.BufferType.L1:
            return False
        if tokens.dtype != ttnn.bfloat16:
            return False
        if tokens.layout != ttnn.ROW_MAJOR_LAYOUT and tuple(tokens.get_tile().tile_shape) != (1, ttnn.TILE_SIZE):
            return False
        spec = mem.shard_spec
        if spec.shape[1] != w.shape[-2] or spec.shape[0] > ttnn.TILE_SIZE:
            return False
        return _core_grid_contains(spec.grid, w.memory_config().shard_spec.grid)

    def _gather_heads(self, q: ttnn.Tensor, w: ttnn.Tensor, rows: int = 1) -> tuple[ttnn.Tensor, ttnn.Tensor]:
        """``rows`` rows' queries ``[1, 1, R, Hi * D]`` and head weights ``[1, 1, R, Hi]`` as the select's replicas on
        :meth:`_select_grid`: ``[num_cores, R * Hi, 1, D]`` and ``[num_cores, 1, R, Hi]``, one all_gather_for_matmul
        each. Each core's shard is the rows themselves, the replica's values row-major. Inputs in DRAM are first
        moved to one core's L1 (all_gather_for_matmul multicasts a one-core shard)."""
        grid = self._select_grid()
        n = grid.num_cores()
        q, w = _l1_sharded(q), _l1_sharded(w)
        query = ttnn.experimental.deepseek.all_gather_for_matmul(q, grid)
        weights = ttnn.experimental.deepseek.all_gather_for_matmul(w, grid)
        ttnn.deallocate(q)
        ttnn.deallocate(w)
        return (
            ttnn.experimental.view(query, [n, rows * self.num_heads, 1, self.head_dim]),
            ttnn.experimental.view(weights, [n, 1, rows, self.num_heads]),
        )

    def select_kv(
        self,
        tokens: ttnn.Tensor,
        q_a: ttnn.Tensor,
        cos_row: ttnn.Tensor,
        sin_row: ttnn.Tensor,
        scache: "DeepSeekV41LayerCache",
        compress_pos: ttnn.Tensor,
        new_row: ttnn.Tensor | None = None,
        new_row_index: ttnn.Tensor | None = None,
        candidates: bool = False,
        build_pool: bool = False,
        page_row: ttnn.Tensor | None = None,
        split_keys: bool | None = None,
        output_row_offset: int | None = None,
        output_row_stride: int | None = None,
        deallocate_inputs: bool = False,
    ) -> ttnn.Tensor:
        """V4's :meth:`~DeepSeekV4Indexer.select_kv`, two-level when ``candidates`` is set, key-split over the
        ranks when ``split_keys`` (default :attr:`split_keys`).

        ``tokens`` / ``q_a`` may hold ``T`` rows of one session (``decode`` with ``S == T``, or ``decode_block``):
        ``cos_row`` / ``sin_row`` are then ROW_MAJOR ``[1, 1, T, Rd]``, ``compress_pos`` ``[T]``, and ``new_row`` /
        ``new_row_index`` ``[1, 1, n, Dh]`` / ``[n]``. One call selects every row's top-k at its own position, row
        ``j`` into ``scache.sel_kv_rows`` at ``output_row_offset + j * output_row_stride`` (defaulting to
        ``sliding_window`` and ``sliding_window + index_topk``).

        The candidate source then also writes its blocks into ``scache.cand_blocks`` / ``pool_count`` (or
        ``cand_blocks_rows`` / ``pool_count_rows`` for ``T > 1``). A consumer selects from ``scache.pool_keys``
        (or ``pool_keys_rows`` with ``pool_masks_rows`` / ``pool_counts_rows``) and gathers ``comp_kv`` rows
        through ``pool_rows``; ``build_pool`` first builds that pool from the source's blocks.

        ``page_row`` (INT32 ROW_MAJOR ``[1]``) picks the session's row of a shared ``[N, L]``
        ``idx_page_table``; without it the table is ``[1, L]``. Block ids are logical (a session's
        entry ``w`` is at logical block ``w // 64``) and ``pool_rows`` are physical ``comp_kv`` rows,
        so a consumer's ``new_row_index`` is translated through ``idx_page_table`` (``kv_page_table``,
        which the op takes only with ``page_row``) while its selected rows are not. A consumer given
        ``new_row`` therefore needs ``page_row``, also with one session.
        """
        rows = _packed_users(tokens)
        split = self.split_keys if split_keys is None else split_keys
        assert not split or self.tp_size > 1, "a key split needs TP ranks to split over"
        assert not candidates or self.is_candidate_source or self.uses_candidates
        q = self.q_b_proj(_decode_activation(self.q_b_proj, q_a))
        if deallocate_inputs:
            ttnn.deallocate(q_a)
        if q.layout != ttnn.ROW_MAJOR_LAYOUT:
            q_mem = q.memory_config()
            if q.get_tile().tile_shape[0] < 32:
                # ttnn.untilize requires 32-high tiles; sharded_rmsnorm's row-block mode un-tiles (T, 32) directly.
                q_rm = ttnn.experimental.deepseek.sharded_rmsnorm(
                    q,
                    self._untile_q_gain,
                    epsilon=float(1 << 40),
                    output_layout=ttnn.ROW_MAJOR_LAYOUT,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                )
                ttnn.deallocate(q)
            else:
                q_dram = ttnn.to_memory_config(q, ttnn.DRAM_MEMORY_CONFIG)
                ttnn.deallocate(q)
                q_rm = ttnn.to_layout(q_dram, ttnn.ROW_MAJOR_LAYOUT)
                ttnn.deallocate(q_dram)
            q = ttnn.to_memory_config(q_rm, q_mem)
            ttnn.deallocate(q_rm)
        q = _apply_rope(q, cos_row, sin_row, self.rot, self.rope_dim, head_dim=self.head_dim)
        w = self._head_weights(tokens)
        if deallocate_inputs:
            ttnn.deallocate(tokens)
        if w.layout != ttnn.ROW_MAJOR_LAYOUT and w.get_tile().tile_shape[0] < 32:
            w_rm = ttnn.experimental.deepseek.sharded_rmsnorm(
                w,
                self._untile_w_gain,
                epsilon=float(1 << 40),
                output_layout=ttnn.ROW_MAJOR_LAYOUT,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            ttnn.deallocate(w)
            w = w_rm
        # Row j's heads are rows [j * Hi, (j + 1) * Hi) of the query replica.
        if rows == 1 and GATHER_SELECT_HEADS:
            query, weights = self._gather_heads(q, w)
        else:
            query = self._replicate_heads(q, rows * self.num_heads, self.head_dim)
            weights = self._replicate_heads(w, rows, self.num_heads)
        weights = ttnn.experimental.view(weights, [weights.shape[0], 1, rows, self.num_heads])
        cur_pos = ttnn.reshape(compress_pos, [rows])

        extra = {}
        if new_row is not None:
            row = ttnn.to_memory_config(new_row, ttnn.DRAM_MEMORY_CONFIG)
            if row.layout != ttnn.ROW_MAJOR_LAYOUT:
                row = ttnn.to_layout(row, ttnn.ROW_MAJOR_LAYOUT)
            n = row.shape[-2]
            extra = {
                "new_kv_row": ttnn.reshape(row, [1, 1, n, row.shape[-1]]),
                "new_kv_row_index": ttnn.reshape(new_row_index, [n]),
            }
        key_cache, page_table = scache.idx_key_cache, scache.idx_page_table
        if page_row is not None:
            extra["page_table_row_tensor"] = page_row
        # Under a split the merge writes the selected rows and the candidate blocks.
        candidate_outputs = {}
        cand_blocks = scache.cand_blocks if rows == 1 else scache.cand_blocks_rows
        pool_count = scache.pool_count if rows == 1 else scache.pool_count_rows
        if candidates and self.is_candidate_source:
            candidate_outputs = dict(
                candidate_topk_blocks=self.candidate_topk_blocks,
                candidate_block_size=self.candidate_block_size,
                candidate_blocks_output=cand_blocks,
                pool_count_output=pool_count,
            )
            extra.update(
                candidate_topk_blocks=self.candidate_topk_blocks, candidate_block_size=self.candidate_block_size
            )
            if not split:
                extra.update(candidate_blocks_output=cand_blocks, pool_count_output=pool_count)
        elif candidates:
            pool_keys = scache.pool_keys if rows == 1 else scache.pool_keys_rows
            pool_rows = scache.pool_rows if rows == 1 else scache.pool_rows_rows
            pool_page_table = scache.pool_page_table if rows == 1 else scache.pool_page_table_rows
            if build_pool:
                pool_extra = (
                    dict(pool_masks_output=scache.pool_masks_rows, pool_counts_output=scache.pool_counts_rows)
                    if rows > 1
                    else {}
                )
                ttnn.experimental.deepseek.build_candidate_pool(
                    cand_blocks,
                    pool_count,
                    scache.idx_key_cache,
                    scache.idx_page_table,
                    self.candidate_block_size,
                    pool_keys_output=pool_keys,
                    pool_rows_output=pool_rows,
                    page_table_row_tensor=page_row,
                    **pool_extra,
                )
            key_cache, page_table = pool_keys, pool_page_table
            extra.update(
                num_keys_tensor=pool_count if rows == 1 else scache.pool_counts_rows,
                row_table=pool_rows,
            )
            if rows > 1:
                extra["row_mask_table"] = scache.pool_masks_rows
            if new_row is not None:
                # Without kv_page_table the op writes new_kv_row at new_row_index as a raw comp_kv row.
                assert page_row is not None, "a consumer writing new_row needs page_row to map its logical entry"
                extra["kv_page_table"] = scache.idx_page_table
            elif page_row is not None:
                del extra["page_table_row_tensor"]
        output = scache.sel_kv if rows == 1 else scache.sel_kv_rows
        row_offset = self.sliding_window if output_row_offset is None else output_row_offset
        row_stride = (self.sliding_window + self.index_topk) if output_row_stride is None else output_row_stride
        if split:
            extra.update(num_parts=self.tp_size, part_index_tensor=self.part_index)
        else:
            if page_table is scache.idx_page_table and self.unsplit_max_keys:
                extra["max_selectable_keys"] = self.unsplit_max_keys
            extra.update(
                output_tensor=output,
                output_row_offset=row_offset,
                output_row_stride=row_stride,
            )
        sel_kv, scores, *_ = ttnn.experimental.deepseek.fused_lightning_select_kv(
            query,
            key_cache,
            weights,
            scache.comp_kv,
            page_table,
            cur_pos,
            self.index_topk,
            **extra,
        )
        ttnn.deallocate(scores)
        ttnn.deallocate(query)
        ttnn.deallocate(weights)
        if split:
            local = sel_kv
            gathered = ttnn.all_gather(local, dim=2, cluster_axis=self.cluster_axis)
            ttnn.deallocate(local)
            sel_kv = ttnn.experimental.deepseek.merge_select_kv(
                gathered,
                scache.comp_kv,
                self.index_topk,
                output_tensor=output,
                output_row_offset=row_offset,
                output_row_stride=row_stride,
                num_queries=rows,
                **candidate_outputs,
            )
            ttnn.deallocate(gathered)
        if new_row is not None and extra["new_kv_row"].buffer_address() != new_row.buffer_address():
            ttnn.deallocate(extra["new_kv_row"])
        return sel_kv

    def select_kv_batch(
        self,
        tokens: ttnn.Tensor,
        q_a: ttnn.Tensor,
        cos_row: ttnn.Tensor,
        sin_row: ttnn.Tensor,
        scache: "DeepSeekV41LayerCache",
        compress_pos: list,
        page_rows: list,
        candidates: bool = False,
        build_pool: bool = False,
        split_keys: bool | None = None,
        output_row_stride: int | None = None,
        deallocate_inputs: bool = False,
        compress_pos_rows: ttnn.Tensor | None = None,
        page_rows_tensor: ttnn.Tensor | None = None,
    ) -> bool:
        """:meth:`select_kv` of a B=4 batch step: ``tokens`` / ``q_a`` hold ``R`` rows, row ``j`` one token of its
        own session, which selects from that session's index keys. Row ``j``'s top-k goes into ``scache.sel_kv_rows``
        at ``j * output_row_stride`` (default ``index_topk``).

        With ``R`` dividing the TP ranks, :data:`ROW_SPLIT_SELECT` and ``compress_pos_rows`` / ``page_rows_tensor``
        (the rows' positions and page-table rows as INT32 ``[R]``), each row is selected by its own ranks only
        (:meth:`_select_rows_split`: rank ``r`` row ``r`` at ``R`` = TP, a pair of ranks a row at ``R`` = TP / 2)
        instead of every rank selecting every row; ``split_keys`` is then moot. With one rank a row it writes
        ``scache.sel_tile_rows`` (TILE) directly and returns True; otherwise the rows land in ``scache.sel_kv_rows``
        (ROW_MAJOR) for the caller to tilize, and it returns False.

        ``compress_pos`` and ``page_rows`` are ``R`` INT32 ``[1]`` tensors: row ``j``'s select position (``4 * keys
        - 1``) and its session's row of ``idx_page_table``. The projections run once for all rows; each row then
        scores its own session's keys in a one-row select (a key split's merge, and the two-level select's
        candidate blocks and pool in ``scache.batch_candidates[j]``, per row too). The rows' new entries are
        already in ``comp_kv`` and ``idx_key_cache`` (compress_pool_decode writes them), so no ``new_row`` here.
        """
        rows = _packed_users(tokens)
        assert len(compress_pos) == rows and len(page_rows) == rows, (rows, len(compress_pos), len(page_rows))
        # The ranks per row: 1 at B=4 (rank r selects row r), 2 at B=2 (each row's keys over a pair of ranks).
        parts = self.tp_size // rows if rows > 1 and self.tp_size % rows == 0 else 0
        row_split = ROW_SPLIT_SELECT and parts >= 1 and compress_pos_rows is not None and page_rows_tensor is not None
        split = (self.split_keys if split_keys is None else split_keys) and not row_split
        assert not split or self.tp_size > 1, "a key split needs TP ranks to split over"
        assert not candidates or self.is_candidate_source or self.uses_candidates
        stride = self.index_topk if output_row_stride is None else output_row_stride
        q = self.q_b_proj(_decode_activation(self.q_b_proj, q_a))
        if deallocate_inputs:
            ttnn.deallocate(q_a)
        if q.layout != ttnn.ROW_MAJOR_LAYOUT:
            q_mem = q.memory_config()
            # sharded_rmsnorm's row-block mode un-tiles (T, 32) tiles directly (ttnn.untilize needs 32-high ones).
            q_rm = ttnn.experimental.deepseek.sharded_rmsnorm(
                q,
                self._untile_q_gain,
                epsilon=float(1 << 40),
                output_layout=ttnn.ROW_MAJOR_LAYOUT,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            ttnn.deallocate(q)
            q = ttnn.to_memory_config(q_rm, q_mem)
            ttnn.deallocate(q_rm)
        q = _apply_rope(q, cos_row, sin_row, self.rot, self.rope_dim, head_dim=self.head_dim)
        w = self._head_weights(tokens)
        if deallocate_inputs:
            ttnn.deallocate(tokens)
        if w.layout != ttnn.ROW_MAJOR_LAYOUT:
            w_rm = ttnn.experimental.deepseek.sharded_rmsnorm(
                w,
                self._untile_w_gain,
                epsilon=float(1 << 40),
                output_layout=ttnn.ROW_MAJOR_LAYOUT,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            ttnn.deallocate(w)
            w = w_rm
        if row_split:
            query, weights = self._gather_heads(q, w, rows)
            self._select_rows_split(
                query, weights, scache, compress_pos_rows, page_rows_tensor, candidates, build_pool, stride
            )
            # One rank per row merges straight into the tiled rows; a pair's merge (two parts) writes sel_kv_rows.
            return parts == 1
        q_dram = ttnn.to_memory_config(q, ttnn.DRAM_MEMORY_CONFIG)
        if q_dram.buffer_address() != q.buffer_address():
            ttnn.deallocate(q)
        w_dram = ttnn.to_memory_config(w, ttnn.DRAM_MEMORY_CONFIG)
        if w_dram.buffer_address() != w.buffer_address():
            ttnn.deallocate(w)
        q_width, w_width = q_dram.shape[-1], w_dram.shape[-1]
        q_dram = ttnn.reshape(q_dram, [1, 1, rows, q_width])
        w_dram = ttnn.reshape(w_dram, [1, 1, rows, w_width])
        n = self._select_grid().num_cores()
        for j in range(rows):
            # Row j's heads and head weights as the one-row select's replicas.
            q_j = ttnn.slice(q_dram, [0, 0, j, 0], [1, 1, j + 1, q_width])
            w_j = ttnn.slice(w_dram, [0, 0, j, 0], [1, 1, j + 1, w_width])
            query = self._replicate_heads(q_j, self.num_heads, self.head_dim)
            weights = ttnn.experimental.view(self._replicate_heads(w_j, 1, self.num_heads), [n, 1, 1, self.num_heads])
            self._select_row(
                query,
                weights,
                scache,
                compress_pos[j],
                page_rows[j],
                scache.batch_candidates[j] if candidates else None,
                build_pool=build_pool,
                split=split,
                row_offset=j * stride,
            )
        ttnn.deallocate(q_dram)
        ttnn.deallocate(w_dram)
        return False

    def _row_split_index(self, rows: int) -> tuple[ttnn.Tensor, ttnn.Tensor | None]:
        """Rank ``r``'s query row and key part in a row split of ``rows`` rows: ``r % rows`` and ``r // rows``
        (INT32 ``[1]`` per rank; no part with one rank a row). Rows vary fastest, so the ranks' pages all-gather
        part-major, as merge_select_kv reads them (page ``p * rows + j``)."""
        if rows == self.tp_size:
            return self.part_index, None
        cached = getattr(self, "_row_split_tensors", {}).get(rows)
        if cached is None:
            ranks = torch.arange(self.tp_size, dtype=torch.int32)
            cached = tuple(
                ttnn.from_torch(
                    t,
                    dtype=ttnn.int32,
                    layout=ttnn.ROW_MAJOR_LAYOUT,
                    device=self.device,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    mesh_mapper=ttnn.ShardTensorToMesh(self.device, dim=0),
                )
                for t in (ranks % rows, ranks // rows)
            )
            self._row_split_tensors = {**getattr(self, "_row_split_tensors", {}), rows: cached}
        return cached

    def _select_rows_split(
        self,
        query: ttnn.Tensor,
        weights: ttnn.Tensor,
        scache: "DeepSeekV41LayerCache",
        cur_pos: ttnn.Tensor,
        page_rows: ttnn.Tensor,
        candidates: bool,
        build_pool: bool,
        stride: int,
    ) -> None:
        """:meth:`select_kv_batch`'s row split: each row is selected by its own ranks (``query`` / ``weights``: every
        row's replicas, consumed; ``cur_pos`` / ``page_rows``: INT32 ``[R]``) over its session's keys, each rank
        returning a candidates page; ``all_gather`` gives every rank every page and ``merge_select_kv`` gathers row
        ``j``'s rows at ``j * stride``.

        One rank a row (``R`` = TP): rank ``r`` selects row ``r`` whole, and the merge (one part a row) writes the
        rows tilized into ``scache.sel_tile_rows``. Two-level: the candidate source writes rank ``r``'s row's blocks
        and pool count into ``scache.batch_candidates[0]`` on rank ``r``, and the consumers build and select from
        that row's pool there, so no rank needs another row's blocks.

        A pair of ranks a row (``R`` = TP / 2, B=2): rank ``r`` scores part ``r // R`` of row ``r % R``'s keys, and
        the merge (two parts a row) writes ``scache.sel_kv_rows`` (ROW_MAJOR). Two-level: the source's merge writes
        every row's candidate blocks and pool count (``cand_blocks_rows`` / ``pool_count_rows`` of
        ``batch_candidates[0]``) on every rank; a consumer builds its row's pool from its row's entries
        (``build_candidate_pool``'s ``query_row_tensor``) and key-splits it over the pair the same way."""
        rows = page_rows.shape[-1]
        parts = self.tp_size // rows
        query_row, part = self._row_split_index(rows)
        cand = scache.batch_candidates[0] if candidates else None
        split = {} if parts == 1 else {"num_parts": parts, "part_index_tensor": part}
        extra = {"page_table_row_tensor": page_rows, "query_row_tensor": query_row, **split}
        merge_candidates = {}
        key_cache, page_table = scache.idx_key_cache, scache.idx_page_table
        if cand is not None and self.is_candidate_source:
            sizes = dict(
                candidate_topk_blocks=self.candidate_topk_blocks, candidate_block_size=self.candidate_block_size
            )
            extra.update(sizes)
            if parts == 1:
                extra.update(candidate_blocks_output=cand["cand_blocks"], pool_count_output=cand["pool_count"])
            else:
                merge_candidates = dict(
                    sizes,
                    candidate_blocks_output=cand["cand_blocks_rows"],
                    pool_count_output=cand["pool_count_rows"],
                )
        elif cand is not None:
            blocks, count = (
                (cand["cand_blocks"], cand["pool_count"])
                if parts == 1
                else (cand["cand_blocks_rows"], cand["pool_count_rows"])
            )
            if build_pool:
                ttnn.experimental.deepseek.build_candidate_pool(
                    blocks,
                    count,
                    scache.idx_key_cache,
                    scache.idx_page_table,
                    self.candidate_block_size,
                    pool_keys_output=cand["pool_keys"],
                    pool_rows_output=cand["pool_rows"],
                    page_table_row_tensor=page_rows,
                    query_row_tensor=query_row,
                )
            # The pool's identity page table maps its blocks; its rows name comp_kv rows directly.
            key_cache, page_table = cand["pool_keys"], cand["pool_page_table"]
            extra = {"num_keys_tensor": count, "row_table": cand["pool_rows"], "query_row_tensor": query_row, **split}
        page, scores, *_ = ttnn.experimental.deepseek.fused_lightning_select_kv(
            query,
            key_cache,
            weights,
            scache.comp_kv,
            page_table,
            cur_pos,
            self.index_topk,
            **extra,
        )
        ttnn.deallocate(scores)
        ttnn.deallocate(query)
        ttnn.deallocate(weights)
        gathered = ttnn.all_gather(page, dim=2, cluster_axis=self.cluster_axis)
        ttnn.deallocate(page)
        ttnn.experimental.deepseek.merge_select_kv(
            gathered,
            scache.comp_kv,
            self.index_topk,
            output_tensor=scache.sel_tile_rows if parts == 1 else scache.sel_kv_rows,
            output_row_offset=0,
            output_row_stride=stride,
            num_queries=rows,
            **merge_candidates,
        )
        ttnn.deallocate(gathered)

    def _select_row(
        self,
        query: ttnn.Tensor,
        weights: ttnn.Tensor,
        scache: "DeepSeekV41LayerCache",
        cur_pos: ttnn.Tensor,
        page_row: ttnn.Tensor,
        cand: dict | None,
        build_pool: bool,
        split: bool,
        row_offset: int,
    ) -> None:
        """One row of :meth:`select_kv_batch`: the one-row select of ``query`` / ``weights`` (replicas on the select
        grid, consumed) over session ``page_row``'s keys into ``scache.sel_kv_rows`` at ``row_offset``. ``cand``:
        the row's two-level buffers (``None``: one level)."""
        extra = {"page_table_row_tensor": page_row}
        candidate_outputs = {}
        key_cache, page_table = scache.idx_key_cache, scache.idx_page_table
        if cand is not None and self.is_candidate_source:
            candidate_outputs = dict(
                candidate_topk_blocks=self.candidate_topk_blocks,
                candidate_block_size=self.candidate_block_size,
                candidate_blocks_output=cand["cand_blocks"],
                pool_count_output=cand["pool_count"],
            )
            extra.update(
                candidate_topk_blocks=self.candidate_topk_blocks, candidate_block_size=self.candidate_block_size
            )
            if not split:
                extra.update(candidate_blocks_output=cand["cand_blocks"], pool_count_output=cand["pool_count"])
        elif cand is not None:
            if build_pool:
                ttnn.experimental.deepseek.build_candidate_pool(
                    cand["cand_blocks"],
                    cand["pool_count"],
                    scache.idx_key_cache,
                    scache.idx_page_table,
                    self.candidate_block_size,
                    pool_keys_output=cand["pool_keys"],
                    pool_rows_output=cand["pool_rows"],
                    page_table_row_tensor=page_row,
                )
            # The pool's identity page table maps its blocks; its rows name comp_kv rows directly.
            key_cache, page_table = cand["pool_keys"], cand["pool_page_table"]
            extra.update(num_keys_tensor=cand["pool_count"], row_table=cand["pool_rows"])
            del extra["page_table_row_tensor"]
        output = scache.sel_kv_rows
        if split:
            extra.update(num_parts=self.tp_size, part_index_tensor=self.part_index)
        else:
            extra.update(output_tensor=output, output_row_offset=row_offset, output_row_stride=self.index_topk)
        sel_kv, scores, *_ = ttnn.experimental.deepseek.fused_lightning_select_kv(
            query,
            key_cache,
            weights,
            scache.comp_kv,
            page_table,
            cur_pos,
            self.index_topk,
            **extra,
        )
        ttnn.deallocate(scores)
        ttnn.deallocate(query)
        ttnn.deallocate(weights)
        if split:
            gathered = ttnn.all_gather(sel_kv, dim=2, cluster_axis=self.cluster_axis)
            ttnn.deallocate(sel_kv)
            ttnn.experimental.deepseek.merge_select_kv(
                gathered,
                scache.comp_kv,
                self.index_topk,
                output_tensor=output,
                output_row_offset=row_offset,
                output_row_stride=self.index_topk,
                num_queries=1,
                **candidate_outputs,
            )
            ttnn.deallocate(gathered)


class DeepSeekV41LayerCache(_StaticLayerCache):
    """V4's layer cache plus V4.1's group buffers.

    ``sel_tile`` is the TILE DRAM ``[1, 1, window + index_topk, Dh]`` SDPA reads. ``new_kv_row`` /
    ``new_key_row`` are ROW_MAJOR DRAM ``[1, 1, 1, Dh]`` / ``[1, 1, 1, index_head_dim]``: the
    compressed-KV row and index key the kv source wrote this step, carried to stages that select
    from the group without holding its source. They are ``None`` where no such stage exists.

    ``dense_kv`` (TILE DRAM ``[1, 1, N * index_topk, Dh]``, beside ``comp_kv``) holds each session's first
    ``index_topk`` compressed entries in entry order, session slot ``s`` at rows ``[s * index_topk, (s + 1) *
    index_topk)``. While a group has at most ``index_topk`` entries the select keeps all of them, so a dense
    step (:meth:`DeepSeekV41Attention.decode` with ``dense``) attends the slot's rows here in place instead of
    scoring them into ``sel_tile``. Every step that writes an entry below ``index_topk`` writes it here too.

    Under speculative decode a ratio > 1 kv source's ``win_kv`` / ``win_gate`` are deeper than the ratio
    (``[1, 1, rows, Dh]``, row ``pos % rows``): a rejected draft's row then lands in a slot of its own, and
    the next group's pool reads the row before it through ``win_prev`` (see :meth:`DeepSeekV41Attention.decode`).

    The candidate source's group, when the context outgrows the candidate pool, also has the
    source's ``cand_blocks`` (INT32 ROW_MAJOR ``[1, candidate_topk_blocks]``) and ``pool_count``
    (INT32 ``[1]``), carried to every stage of the group. Stages with a candidate consumer add the
    pool: ``pool_keys`` (TILE ``[P / 64, 1, 64, index_head_dim]``, ``P = candidate_topk_blocks *
    candidate_block_size``), ``pool_rows`` (INT32 ``[1, P]``, the ``comp_kv`` row of each pool key)
    and ``pool_page_table`` (the identity over the pool's blocks).

    With several sessions, ``kv`` is TILE ``[1, 1, N * window, Dh]`` (session slot ``s`` at rows
    ``[s * window, (s + 1) * window)``) and ``win_kv`` / ``win_gate`` are ``[1, 1, N * 32, Dh]``
    (slot ``s`` at row ``s * 32``). A step copies its slot's rows out with ``fill_cache``'s
    ``input_row_offset_tensor``: a compressed layer straight into ``sel_tile``, a sliding layer into
    ``ring_view`` (TILE ``[1, 1, window, Dh]``, which SDPA reads), a kv source's window into
    ``win_view_kv`` /     ``win_view_gate`` (TILE ``[1, 1, 32, Dh]``). The views are ``None`` with
    one session's dense buffers.

    A cache built for ``T``-row steps (:meth:`DeepSeekV41Attention.decode` with ``S == T``) also has
    ``sel_kv_rows`` (ROW_MAJOR) and ``sel_tile_rows`` (TILE), DRAM ``[1, 1, T * (window + index_topk), Dh]``:
    row ``j``'s ``[ring | selected]`` at rows ``[j * (window + index_topk), (j + 1) * (window + index_topk))``.
    Single-row steps keep using ``sel_kv`` / ``sel_tile``, so the two kinds of step interleave. A B=4 batch step
    (:meth:`DeepSeekV41Attention.decode_block` with ``batch``) writes row ``j``'s selections at ``j * index_topk``
    of the same buffers, and its two-level select keeps each row's candidate blocks and pool in
    ``batch_candidates[j]``. Where the
    group has ``new_kv_row``, a ``T``-row step of its kv source leaves the rows of the ``n`` groups it closed
    in ``new_kv_rows`` / ``new_key_rows`` (DRAM ``[1, 1, n, Dh]`` / ``[1, 1, n, index_head_dim]``, fresh each
    step), and a stage without the source receives them there.
    """

    __slots__ = (
        "sel_tile",
        "sel_kv_rows",
        "sel_tile_rows",
        "new_kv_row",
        "new_key_row",
        "new_kv_rows",
        "new_key_rows",
        "cand_blocks",
        "pool_count",
        "pool_keys",
        "pool_rows",
        "pool_page_table",
        "cand_blocks_rows",
        "pool_count_rows",
        "pool_keys_rows",
        "pool_rows_rows",
        "pool_masks_rows",
        "pool_counts_rows",
        "pool_page_table_rows",
        "ring_view",
        "win_view_kv",
        "win_view_gate",
        "dense_kv",
        "batch_candidates",
    )

    def __init__(
        self,
        sel_tile=None,
        sel_kv_rows=None,
        sel_tile_rows=None,
        new_kv_row=None,
        new_key_row=None,
        cand_blocks=None,
        pool_count=None,
        pool_keys=None,
        pool_rows=None,
        pool_page_table=None,
        cand_blocks_rows=None,
        pool_count_rows=None,
        pool_keys_rows=None,
        pool_rows_rows=None,
        pool_masks_rows=None,
        pool_counts_rows=None,
        pool_page_table_rows=None,
        ring_view=None,
        win_view_kv=None,
        win_view_gate=None,
        dense_kv=None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.dense_kv = dense_kv
        self.sel_tile = sel_tile
        self.sel_kv_rows = sel_kv_rows
        self.sel_tile_rows = sel_tile_rows
        self.new_kv_row = new_kv_row
        self.new_key_row = new_key_row
        self.new_kv_rows = None
        self.new_key_rows = None
        self.cand_blocks = cand_blocks
        self.pool_count = pool_count
        self.pool_keys = pool_keys
        self.pool_rows = pool_rows
        self.pool_page_table = pool_page_table
        self.cand_blocks_rows = cand_blocks_rows
        self.pool_count_rows = pool_count_rows
        self.pool_keys_rows = pool_keys_rows
        self.pool_rows_rows = pool_rows_rows
        self.pool_masks_rows = pool_masks_rows
        self.pool_counts_rows = pool_counts_rows
        self.pool_page_table_rows = pool_page_table_rows
        self.ring_view = ring_view
        self.win_view_kv = win_view_kv
        self.win_view_gate = win_view_gate
        # A B=4 batch step's per-row candidate buffers (one :func:`candidate_buffers` dict per row), on the candidate
        # source's group; see :meth:`DeepSeekV41Indexer.select_kv_batch`.
        self.batch_candidates = None


def _rows_on_one_core(x: ttnn.Tensor) -> ttnn.Tensor:
    """``[1, 1, R, F]`` -> ROW_MAJOR, height-sharded on one core (shard ``[R, F]``): one user's ``R`` rows,
    which ``paged_update_cache`` writes at ``R`` positions in one call. :func:`_one_row_per_user` at ``R == 1``."""
    r, f = x.shape[-2], x.shape[-1]
    grid = ttnn.num_cores_to_corerangeset(1, x.device().compute_with_storage_grid_size(), row_wise=True)
    want = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(grid, [r, f], ttnn.ShardOrientation.ROW_MAJOR),
    )
    if x.layout == ttnn.ROW_MAJOR_LAYOUT and x.memory_config() == want:
        return x
    if x.is_sharded():
        x = ttnn.to_memory_config(x, ttnn.DRAM_MEMORY_CONFIG)
    if x.layout != ttnn.ROW_MAJOR_LAYOUT:
        x = ttnn.to_layout(x, ttnn.ROW_MAJOR_LAYOUT)
    return ttnn.to_memory_config(x, want)


def _stash_row(row: ttnn.Tensor, buffer: ttnn.Tensor) -> None:
    """Copy the one-row ``row`` (any layout / memory) into the persistent ROW_MAJOR DRAM ``buffer``."""
    dram = ttnn.to_memory_config(row, ttnn.DRAM_MEMORY_CONFIG)
    rm = ttnn.to_layout(dram, ttnn.ROW_MAJOR_LAYOUT)
    ttnn.copy(ttnn.reshape(rm, list(buffer.shape)), buffer)
    if dram.buffer_address() != row.buffer_address():
        ttnn.deallocate(dram)
    ttnn.deallocate(rm)


class DeepSeekV41Attention(DeepSeekV4Module):
    """V4.1 decode attention for layer ``layer_idx``.

    ``weights`` comes from :func:`~..config.attention_weights`. Weights the checkpoint keeps
    in bf16 (index ``wk`` / ``weights_proj``) stay bf16, the compressor's wkv / wgate are bfloat8_b
    (bf16 with :data:`COLUMN_COMPRESSOR` off); the rest use ``weight_dtype``.

    ``tp_size > 1`` expects a 1xTP ``device``: q_a and kv stay full-width on every rank, q_b
    is head-sharded, o_a runs on each rank's complete output groups and the row-parallel o_b
    all-reduces its partials. The compressor's wkv / wgate are column-split (row-parallel and
    all-reduced with :data:`COLUMN_COMPRESSOR` off) and its rows gathered, and the indexer projections
    are replicated, so every rank writes the same caches; the select scores a share of the keys on each
    rank and merges (see :class:`DeepSeekV41Indexer`), so every rank still selects the same rows.
    A one-row step through ``attention_qkv_decode`` computes the compressor's columns inside it.

    ``use_prefetcher`` streams q_a, q_b, kv, o_a and o_b through the rings of
    :func:`~.decode_prefetch.prefetch_rings`, in ``prefetch_buffers``; a ``fused_qkv`` layer's one-row steps run
    q / kv as ``attention_qkv_decode``, which takes q_a's, kv's and q_b's slabs off the
    :data:`~.decode_prefetch.FUSED_Q_A_RING` / :data:`~.decode_prefetch.FUSED_KV_RING` and shared rings when
    ``prefetch_buffers`` holds them, and its other steps read the three from DRAM.

    ``input_gain`` (the decoder's input RMSNorm gain ``[D]``, or a thunk) is folded into every projection
    of :meth:`decode`'s ``hidden`` (q_a, kv, the compressor's and the indexer's ``weights_proj``), so
    ``hidden`` drops the gain: ``x / rms(x)`` (a unit-gain norm), or, unless :attr:`needs_normed_input`, the
    un-normalized ``x`` itself. q_a and kv are RMS-normalized right after, which cancels the ``1 / rms``;
    so is the ratio-1 compressor's latent, and the select's scores are linear in ``weights_proj``. Only a
    ratio-2 compressor mixes two tokens' projections before its norm, so it needs the scale.
    """

    def __init__(
        self,
        config,
        layer_idx: int,
        weights: dict,
        device,
        cache=None,
        weight_dtype=ttnn.bfloat16,
        tp_size: int = 1,
        use_prefetcher: bool = False,
        prefetch_buffers=None,
        input_gain=None,
    ):
        cache = _as_cache(cache)
        sys_cfg = active_system_config()
        self.layer_idx = layer_idx
        self.device = device
        self.tp_size = tp_size
        self.num_heads = config.num_attention_heads
        self.local_num_heads = self.num_heads // tp_size
        self.head_dim = config.head_dim
        self.rope_dim = config.qk_rope_head_dim
        self.o_groups = config.o_groups
        self.local_o_groups = self.o_groups // tp_size
        self.o_lora_rank = config.o_lora_rank
        self.eps = config.rms_norm_eps
        self.scaling = self.head_dim**-0.5

        if use_prefetcher and prefetch_buffers is None:
            prefetch_buffers = make_prefetch_buffers(device, weight_dtype, tp_size=tp_size)
        rings = prefetch_rings(tp_size) if use_prefetcher else {}
        replicate = ttnn.ReplicateTensorToMesh(device) if tp_size > 1 else None
        self.qkv_tp_strategy = "replicated"
        tp_tag = f".tp{tp_size}.{self.qkv_tp_strategy}" if tp_size > 1 else ""
        fold_tag = ".gfold" if input_gain is not None else ""

        # Only a scoring select (select and not dense) reads q_a. A one-row step without one runs q / kv as
        # attention_qkv_decode, taking q_a's, kv's and q_b's slabs off its own rings (or DRAM); their
        # matmul_decodes below serve the other steps from DRAM, off the rings, so the rings still pop in
        # prefetch order.
        grid = device.compute_with_storage_grid_size()
        self.fused_qkv = (
            _FUSED_QKV
            and grid.x >= _FUSED_QKV_GRID.bounding_box().end.x + 1
            and grid.y >= _FUSED_QKV_GRID.bounding_box().end.y + 1
        )
        qkv_rings = {} if self.fused_qkv else rings

        # q_a mcasts its normalized output onto q_b's 8x8 B grid. Under the prefetcher its B cores sit on
        # their ring's receivers beside that grid, and the writer unicasts into a staging buffer there first.
        self.q_a_proj = LinearDecode(
            _fold_input_gain(weights["q_a_proj.weight"], input_gain),
            device,
            cache.file(f"q_a_proj{tp_tag}.full{fold_tag}"),
            dtype=weight_dtype,
            mesh_mapper=replicate,
            **DECODE_LAYOUTS["q_a_proj"],
            **ring_prefetch(qkv_rings, "q_a_proj", prefetch_buffers, device, weight_dtype),
            rectangle_b_grid=True,
            use_rm_hs=True,
            dram_sharded_weight=True,
        )
        self.kv_proj = LinearDecode(
            _fold_input_gain(weights["kv_proj.weight"], input_gain),
            device,
            cache.file(f"kv_proj{tp_tag}.full{fold_tag}"),
            dtype=weight_dtype,
            mesh_mapper=replicate,
            **DECODE_LAYOUTS["kv_proj"],
            **ring_prefetch(qkv_rings, "kv_proj", prefetch_buffers, device, weight_dtype),
            use_rm_hs=True,
            dram_sharded_weight=True,
        )
        # One replica of kv on core (0,0): the writer unicasts producer slices into that dest bbox.
        self.kv_proj.set_output_core_grid(
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))})
        )
        self.q_b_proj = LinearDecode(
            weights["q_b_proj.weight"],
            device,
            cache.file(f"q_b_proj{tp_tag}.rect"),
            dtype=weight_dtype,
            mesh_mapper=ttnn.ShardTensorToMesh(device, dim=-1) if tp_size > 1 else None,
            **{**DECODE_LAYOUTS["q_b_proj"], "N": DECODE_LAYOUTS["q_b_proj"]["N"] // tp_size},
            **ring_prefetch(qkv_rings, "q_b_proj", prefetch_buffers, device, weight_dtype),
            rectangle_b_grid=True,
            use_rm_hs=True,
            dram_sharded_weight=True,
        )
        self.o_b_proj = LinearDecode(
            weights["o_b_proj.weight"],
            device,
            cache.file(f"o_b_proj.tp{tp_size}.row.rect"),
            dtype=weight_dtype,
            mesh_mapper=ttnn.ShardTensorToMesh(device, dim=-2),
            **{**DECODE_LAYOUTS["o_b_proj"], "K": DECODE_LAYOUTS["o_b_proj"]["K"] // tp_size},
            **ring_prefetch(rings, "o_b_proj", prefetch_buffers, device, weight_dtype),
            rectangle_b_grid=True,
            use_rm_hs=True,
            dram_sharded_weight=True,
        )
        # q_a's and kv's RMSNorms ride their matmul epilogues; q_a's mcasts a ROW_MAJOR
        # HEIGHT_SHARDED replica onto every q_b B core, which q_b reads as A.
        assert self.q_a_proj.can_fuse_rms_norm() and self.kv_proj.can_fuse_rms_norm()
        self.q_a_proj.set_output_core_grid(self.q_b_proj.b_core_grid())
        q_a_norm, kv_norm = (w() if callable(w) else w for w in (weights["q_a_norm.weight"], weights["kv_norm.weight"]))
        self.q_a_proj.enable_fused_rms_norm(self.eps, q_a_norm)
        self.kv_proj.enable_fused_rms_norm(self.eps, kv_norm)
        self.fused_pipes = None
        self.fused_prefetch_queued = False
        if self.fused_qkv:
            # kv's and q_b's weights already hold one slab per kv / q_b core; q_a's is cut 32 wide, one slab per
            # q_a core. Both gammas sit one tile per core with the outputs they scale.
            self.fused_w_q_a = ttnn.to_memory_config(
                self.q_a_proj.weight,
                ttnn.MemoryConfig(
                    ttnn.BufferType.DRAM,
                    ttnn.NdShardSpec(
                        ttnn.Shape([self.q_a_proj.K, ttnn.TILE_SIZE]),
                        ttnn.CoreRangeSet(
                            {ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(device.dram_grid_size().x - 1, 0))}
                        ),
                        ttnn.ShardOrientation.ROW_MAJOR,
                        ttnn.ShardDistributionStrategy.ROUND_ROBIN_1D,
                    ),
                ),
            )
            self.fused_q_a_gamma, self.fused_kv_gamma = (
                ttnn.from_torch(
                    g.reshape(1, -1),
                    dtype=ttnn.bfloat16,
                    layout=ttnn.TILE_LAYOUT,
                    tile=SINGLE_USER_TILE,
                    device=device,
                    memory_config=fused_rms_norm_gamma_memory_config(g.numel(), cores),
                    mesh_mapper=replicate,
                )
                for g, cores in ((q_a_norm, _FUSED_Q_A_CORES), (kv_norm, _FUSED_KV_CORES))
            )
            # Under the prefetcher a one-row step's slabs stream in through their rings, q_b's through the
            # shared ring ahead of o_a's, while it holds a whole q_b slab (TP4's, not TP1's).
            shared = prefetch_buffers.get(rings["q_b_proj"].key) if use_prefetcher else None
            q_b_slab = _slab_bytes(
                weight_dtype, (self.q_b_proj.K, self.q_b_proj.N // DECODE_LAYOUTS["q_b_proj"]["n_blocks"])
            )
            if FUSED_Q_A_RING in (prefetch_buffers or {}) and shared and shared[0].ring_size() >= q_b_slab:
                self.fused_pipes = {
                    "q_a": prefetch_buffers[FUSED_Q_A_RING],
                    "kv": prefetch_buffers[FUSED_KV_RING],
                    "q_b": shared,
                }

        # Grouped o_a, block-diagonal over o_groups: one batched matmul_decode, batch axis = group.
        in_per_group = (self.num_heads * self.head_dim) // self.o_groups
        o_a_layout = check_decode_layout("o_a_proj", in_per_group, self.o_lora_rank, batch=self.o_groups)
        b_blocks = o_a_layout["b_blocks"] // tp_size
        n_blocks = o_a_layout["n_blocks"] * tp_size
        self.o_a_proj = BatchedLinearDecode(
            weights["o_a_proj.weight"],
            device,
            cache.file(f"o_a_proj.tp{tp_size}.b{b_blocks}n{n_blocks}" if tp_size > 1 else "o_a_proj"),
            dtype=weight_dtype,
            batch=self.local_o_groups,
            global_batch=self.o_groups,
            K=in_per_group,
            N=self.o_lora_rank,
            b_blocks=b_blocks,
            n_blocks=n_blocks,
            mesh_mapper=ttnn.ShardTensorToMesh(device, dim=3) if tp_size > 1 else None,
            preprocess=lambda w: w.reshape(self.o_groups, self.o_lora_rank, in_per_group).transpose(1, 2).contiguous(),
            **ring_prefetch(rings, "o_a_proj", prefetch_buffers, device, weight_dtype),
            dram_sharded_weight=True,
        )
        # o_b reads o_a's result as replicated ROW_MAJOR HEIGHT_SHARDED A; NOC mcast needs a filled rectangle.
        self.o_a_proj.set_output_core_grid(ttnn.CoreRangeSet({self.o_b_proj.b_core_grid().bounding_box()}))
        if self.fused_qkv:
            # With attention_qkv_decode serving every other step, these matmul_decodes run only for a scoring select.
            for proj in (self.q_a_proj, self.q_b_proj, self.kv_proj):
                proj.set_dram_stream(_SELECT_DRAM_STREAM_BYTES)

        # SDPA-decode multiplies ``scale`` into the sink too; the reference leaves it unscaled.
        sinks = weights["sinks"]
        sinks = sinks() if callable(sinks) else sinks
        sdpa_sink = sinks.reshape(self.num_heads, 1).float() / self.scaling
        self.sdpa_sinks_tt = ttnn.from_torch(
            torch.nn.functional.pad(sdpa_sink, (0, ttnn.TILE_SIZE - 1), "constant", value=0.0),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            mesh_mapper=ttnn.ShardTensorToMesh(device, dim=0) if tp_size > 1 else None,
        )
        self._sdpa_pcfg = sys_cfg.attention.sdpa_program_config(device)
        # The rotate-half matrix must stay precise (a bf4 rotation would corrupt RoPE).
        self.rot = _load_weight(_interleaved_rotate_matrix(self.rope_dim), device, cache_file_name=cache.file("rot"))

        self.window = config.sliding_window
        self.index_topk = config.index_topk
        self.compress_ratio = config.compress_ratios[layer_idx]
        assert self.compress_ratio in (0, 1, 2), f"no compressor for ratio {self.compress_ratio}"
        self.is_kv_source = layer_idx in config.kv_source_layer_ids
        self.is_index_source = layer_idx in config.index_source_layer_ids
        # A ratio-2 compressor pools two tokens' projections before its norm, so each needs its own 1 / rms.
        self.needs_normed_input = self.is_kv_source and self.compress_ratio > 1
        # A source's new entry reaches the compressed KV through its own select.
        assert self.is_index_source or not self.is_kv_source
        self.comp_proj = self.comp_kv_proj = self.comp_gate_proj = None
        self.fused_comp_row = None
        if self.is_kv_source and COLUMN_COMPRESSOR:
            # Rank r's columns: wkv's r-th Dh / TP rows of [N, K], then wgate's. Every rank reads its own
            # columns at full K, so the ranks' rows only need gathering, not summing. One 1x32 output tile
            # per B core, kv's B cores first, then the rest of the tokens replica's: the slab per tile is
            # the one attention_qkv_decode reads for it.
            comp_kv_w = _fold_input_gain(weights["compressor.wkv.weight"], input_gain)
            comp_gate_w = (
                _fold_input_gain(weights["compressor.wgate.weight"], input_gain) if self.compress_ratio > 1 else None
            )
            comp_cols = self.head_dim // tp_size
            comp_n = comp_cols * (2 if comp_gate_w is not None else 1)

            def comp_weight():
                parts = [w() if callable(w) else w for w in (comp_kv_w, comp_gate_w) if w is not None]
                return torch.cat([p[r * comp_cols : (r + 1) * comp_cols] for r in range(tp_size) for p in parts])

            comp_blocks = comp_n // ttnn.TILE_SIZE
            comp_cores = _receiver_cores_in_order(self.kv_proj.b_core_grid())
            taken = {(c.x, c.y) for c in comp_cores}
            comp_cores += [
                c for c in _receiver_cores_in_order(self._decode_activation_grid()) if (c.x, c.y) not in taken
            ]
            self.comp_proj = LinearDecode(
                comp_weight,
                device,
                cache.file(f"compressor.{'wkv_wgate' if comp_gate_w is not None else 'wkv'}.col{tp_size}{fold_tag}"),
                dtype=ttnn.bfloat8_b,
                K=DECODE_LAYOUTS["compressor.wkv"]["K"],
                N=comp_n,
                n_blocks=comp_blocks,
                mesh_mapper=ttnn.ShardTensorToMesh(device, dim=-1) if tp_size > 1 else None,
                use_rm_hs=True,
                dram_sharded_weight=True,
                b_core_grid=(
                    ttnn.CoreRangeSet({ttnn.CoreRange(c, c) for c in comp_cores[:comp_blocks]})
                    if len(comp_cores) >= comp_blocks
                    else None
                ),
            )
            if self.fused_qkv:
                # attention_qkv_decode's compressor columns of one row; every rank writes its own.
                self.fused_comp_row = ttnn.from_torch(
                    torch.zeros(1, 1, 1, comp_n),
                    dtype=ttnn.bfloat16,
                    layout=ttnn.ROW_MAJOR_LAYOUT,
                    device=device,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    mesh_mapper=replicate,
                )
        elif self.is_kv_source:
            # On kv's B cores (its ring's receivers under the prefetcher), which the decode
            # all-gather replica of the tokens already covers. Under TP both are row-parallel: the
            # matmuls are DRAM-bandwidth bound, and a replicated weight has every rank read all of it.
            comp_tp = f".tp{tp_size}" if tp_size > 1 else ""
            comp_mapper = ttnn.ShardTensorToMesh(device, dim=-2) if tp_size > 1 else None
            self.comp_kv_proj = LinearDecode(
                _fold_input_gain(weights["compressor.wkv.weight"], input_gain),
                device,
                cache.file(f"compressor.wkv{comp_tp}{fold_tag}"),
                dtype=ttnn.bfloat16,
                K=DECODE_LAYOUTS["compressor.wkv"]["K"] // tp_size,
                N=DECODE_LAYOUTS["compressor.wkv"]["N"],
                n_blocks=DECODE_LAYOUTS["compressor.wkv"]["n_blocks"],
                mesh_mapper=comp_mapper,
                use_rm_hs=True,
                dram_sharded_weight=True,
                b_core_grid=self.kv_proj.b_core_grid(),
            )
            self.comp_gate_proj = (
                LinearDecode(
                    _fold_input_gain(weights["compressor.wgate.weight"], input_gain),
                    device,
                    cache.file(f"compressor.wgate{comp_tp}{fold_tag}"),
                    dtype=ttnn.bfloat16,
                    K=DECODE_LAYOUTS["compressor.wgate"]["K"] // tp_size,
                    N=DECODE_LAYOUTS["compressor.wgate"]["N"],
                    n_blocks=DECODE_LAYOUTS["compressor.wgate"]["n_blocks"],
                    mesh_mapper=comp_mapper,
                    use_rm_hs=True,
                    dram_sharded_weight=True,
                    b_core_grid=self.kv_proj.b_core_grid(),
                )
                if self.compress_ratio > 1
                else None
            )
        if self.is_kv_source:
            self.comp_norm = DeepSeekV4RMSNorm(
                weights["compressor.norm.weight"], self.eps, device, cache.file("compressor.norm"), sharded=True
            )
            comp_norm = weights["compressor.norm.weight"]
            self.comp_norm_weight = ttnn.from_torch(
                (comp_norm() if callable(comp_norm) else comp_norm).reshape(1, 1, 1, -1),
                dtype=ttnn.bfloat16,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=replicate,
            )
            # The pool's row vectors ``[1, -1, 0, ..]`` and ``[0, 1, 0, ..]`` (see :meth:`_latent`), by window
            # depth: the ratio's own window, or a session's slot view of a shared one.
            self.pool_rows = {}
            if self.compress_ratio > 1:
                for rows in (self.compress_ratio, ttnn.TILE_SIZE):
                    vectors = torch.zeros(2, rows)
                    vectors[0, :2] = torch.tensor([1.0, -1.0])
                    vectors[1, 1] = 1.0
                    self.pool_rows[rows] = tuple(
                        ttnn.from_torch(
                            v.reshape(1, 1, 1, rows),
                            dtype=ttnn.bfloat16,
                            layout=ttnn.TILE_LAYOUT,
                            device=device,
                            mesh_mapper=replicate,
                        )
                        for v in vectors
                    )
            self.index_wk = Linear(weights["indexer.wk.weight"], device, cache.file("indexer.wk"))
            self.index_k_norm = DeepSeekV4RMSNorm(
                weights["indexer.k_norm.weight"], self.eps, device, cache.file("indexer.k_norm"), sharded=True
            )
        if self.is_index_source:
            self.indexer = DeepSeekV41Indexer(
                config,
                layer_idx,
                weights,
                device,
                self.rot,
                cache,
                weight_dtype,
                tp_size=tp_size,
                tokens_grid=self._decode_activation_grid(),
                input_gain=input_gain,
            )

    def prefetch_weights(self, *, one_row: bool = True, fused_qkv: bool | None = None):
        """Queue the prefetched projections in the order :meth:`decode` pops them. ``one_row``: the step this is for
        decodes one row; ``fused_qkv`` (default :func:`fused_qkv_step` of a scoring step for an index source) queues attention_qkv_decode's slabs
        when ``self.fused_pipes`` is built instead of running q_a, kv and q_b from DRAM."""
        use_fused = (not self.is_index_source or FUSED_SELECT_QKV) if fused_qkv is None else fused_qkv
        if one_row and use_fused and self.fused_pipes is not None:
            self._queue_fused_prefetch()
        for proj in (self.q_a_proj, self.q_b_proj, self.kv_proj, self.o_a_proj, self.o_b_proj):
            if proj.use_prefetcher:
                proj.fetch_weights()

    def _queue_fused_prefetch(self):
        """Ask the DRISC senders for attention_qkv_decode's q_a, kv and q_b slabs, one whole slab per ring entry.
        Each op call pops exactly one of each: a missing request hangs it and a doubled one desyncs the rings."""
        for name, weight in (("q_a", self.fused_w_q_a), ("kv", self.kv_proj.weight), ("q_b", self.q_b_proj.weight)):
            ttnn.experimental.queue_tensor_prefetcher_request(
                self.device, [(weight, 1)], prefetcher_pipes=self.fused_pipes[name], capture_into_trace=True
            )
        self.fused_prefetch_queued = True

    def token_replica_grid(self, select: bool = False, dense: bool = False) -> ttnn.CoreRangeSet | None:
        """The rectangle a one-row :meth:`decode` (with these ``select`` / ``dense``) replicates its input row onto
        (``all_gather_for_matmul``), for its caller to build the replica itself; ``None`` if not one rectangle."""
        grid = _FUSED_QKV_GRID if self.fused_qkv and fused_qkv_step(select, dense) else self._decode_activation_grid()
        box = grid.bounding_box()
        if box.grid_size().x * box.grid_size().y != grid.num_cores():
            return None
        return ttnn.CoreRangeSet({box})

    def _decode_activation_grid(self) -> ttnn.CoreRangeSet:
        """Cores that receive the decode all-gather replica of ``tokens``: q_a's B grid, or kv's if it contains it,
        else the rectangle around both (their prefetcher rings sit side by side), which the gather multicasts."""
        grid = self.q_a_proj.b_core_grid()
        kv_grid = self.kv_proj.b_core_grid()
        if _core_grid_contains(grid, kv_grid):
            return grid
        if _core_grid_contains(kv_grid, grid):
            return kv_grid
        return ttnn.CoreRangeSet({grid.merge(kv_grid).bounding_box()})

    def _project_qkv(self, tokens):
        """``q`` ``[M, H_local*Dh]``, ``kv`` ``[M, Dh]`` (both before RoPE) and the normalized q_a latent."""
        _profile(self.device)
        q_a = self.q_a_proj(_decode_activation(self.q_a_proj, tokens))
        q_b_input = _decode_activation(self.q_b_proj, q_a)
        q = self.q_b_proj(q_b_input)
        if q_b_input is not q_a:
            ttnn.deallocate(q_b_input)
        # kv runs after q_b: a ring is one FIFO, so the matmuls pop it in prefetch order.
        kv = self.kv_proj(_decode_activation(self.kv_proj, tokens))
        return q, kv, q_a

    def _qkv(self, tokens, cos, sin):
        """RoPE'd ``q`` ``[1, 1, B, H_local*Dh]``, RoPE'd ``kv`` ``[1, 1, B, Dh]`` and the normalized q_a latent."""
        q, kv, q_a = self._project_qkv(tokens)
        q = _apply_rope(q, cos, sin, self.rot, self.rope_dim, head_dim=self.head_dim)
        kv = _apply_rope(kv, cos, sin, self.rot, self.rope_dim)
        return q, kv, q_a

    def _q_a_output(self, rows: int = 1) -> ttnn.Tensor:
        """An empty ``q_a_output`` for attention_qkv_decode: one ``[rows, q_lora]`` shard per core of the indexer
        wq_b's B grid when the op's q_b cores contain it (wq_b then reads it in place), else of those q_b cores.
        ROW_MAJOR for 1 row, ``(rows, 32)`` TILE for blocks."""
        grid = self.indexer.q_b_proj.b_core_grid()
        if not _core_grid_contains(_FUSED_Q_B_CORES, grid):
            grid = _FUSED_Q_B_CORES
        q_lora = self.q_a_proj.N
        mem = ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(grid, [rows, q_lora], ttnn.ShardOrientation.ROW_MAJOR),
        )
        if rows == 1:
            return ttnn.allocate_tensor_on_device(
                ttnn.Shape([1, 1, grid.num_cores(), q_lora]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, self.device, mem
            )
        spec = ttnn.TensorSpec(
            ttnn.Shape([1, 1, grid.num_cores() * rows, q_lora]),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            memory_config=mem,
            tile=ttnn.Tile((rows, ttnn.TILE_SIZE)),
        )
        return ttnn.allocate_tensor_on_device(spec, self.device)

    def _fused_qkv_into_ring(self, tokens, cos, sin, ring, sliding_pos, comp: bool = False, q_a_out=None):
        """:meth:`_qkv` of one row as attention_qkv_decode, writing its kv into ``ring`` at ``sliding_pos``.
        ``tokens`` is the replica on ``_FUSED_QKV_GRID``; returns q ``[1, 1, H_local, Dh]`` as SDPA reads it.
        ``comp`` also writes this rank's compressor columns of the row into ``fused_comp_row``; ``q_a_out``
        (:meth:`_q_a_output`) receives the row's q_a * gamma for the indexer."""
        _profile(self.device)
        pipes = []
        if self.fused_pipes is not None:
            if not self.fused_prefetch_queued:
                self._queue_fused_prefetch()
            self.fused_prefetch_queued = False
            pipes = [*self.fused_pipes["q_a"], *self.fused_pipes["kv"], *self.fused_pipes["q_b"]]
        return ttnn.experimental.deepseek.attention_qkv_decode(
            tokens,
            self.fused_w_q_a,
            self.kv_proj.weight,
            self.q_b_proj.weight,
            self.fused_q_a_gamma,
            self.fused_kv_gamma,
            cos,
            sin,
            ring,
            sliding_pos,
            epsilon=self.eps,
            prefetcher_pipes=pipes,
            w_comp=self.comp_proj.weight if comp else None,
            comp_output=self.fused_comp_row if comp else None,
            q_a_output=q_a_out,
        )

    def _sdpa(
        self,
        q,
        kv,
        mask,
        sdpa_cur_pos,
        memory_config,
        sdpa_lengths=None,
        selected_kv=None,
        selected_row_offset=0,
        cos=None,
        sin=None,
    ):
        """SDPA-decode of ``q`` ``[1, B, H_local, Dh]`` over K == V ``kv`` ``[B or 1, 1, Skv, Dh]``.

        Exactly one of ``sdpa_cur_pos`` (causal, ``[B]``) / ``mask`` (additive ``[B or 1, 1, 1, Skv]``) /
        ``sdpa_lengths`` bounds the KV axis. ``sdpa_lengths`` (INT32 ``[..., 2, 3 or 4]``, ``B == 1``) attends
        ``[0]`` ring rows of ``kv`` from row ``[2]`` (0 when absent: a session slot's ring in a shared
        ``kv``) and the first ``[1]`` selected rows of ``selected_kv`` from row ``selected_row_offset + [3]``
        (``[3]`` 0 when absent: a session slot's rows in a shared ``dense_kv``), with ``flash_mqa_decode``.
        """
        if sdpa_lengths is not None:
            return ttnn.experimental.deepseek.flash_mqa_decode(
                q,
                kv,
                sdpa_lengths,
                selected_kv=selected_kv,
                selected_row_offset=selected_row_offset,
                ring_rows=self.window,
                selected_rows=self.index_topk if selected_kv is not None else 0,
                attention_sink=self.sdpa_sinks_tt,
                scale=self.scaling,
                k_chunk_size=_FLASH_MQA_K_CHUNK,
                num_s_blocks=_FLASH_MQA_S_BLOCKS,
                memory_config=memory_config,
                compute_kernel_config=_FLASH_MQA_COMPUTE,
                cos=cos,
                sin=sin,
            )
        sdpa_kwargs = dict(
            attention_sink=self.sdpa_sinks_tt,
            scale=self.scaling,
            program_config=self._sdpa_pcfg,
            compute_kernel_config=_HIFI4_SDPA,
            memory_config=memory_config,
        )
        if sdpa_cur_pos is not None:
            # No V tensor: the reader builds each V chunk from the K chunk already in L1, so KV is read once.
            return ttnn.transformer.flash_multi_latent_attention_decode(
                q, kv, head_dim_v=self.head_dim, is_causal=True, cur_pos_tensor=sdpa_cur_pos, **sdpa_kwargs
            )
        # The V-from-K mode only accepts causal, so masked steps read K and V separately.
        # The op compares logical head counts, so the mask is materialised across H.
        h = self.local_num_heads
        if mask.shape[-2] != h:
            mask = ttnn.repeat(mask, ttnn.Shape([1, 1, h, 1]))
        return ttnn.transformer.scaled_dot_product_attention_decode(
            q, kv, kv, is_causal=False, attn_mask=mask, **sdpa_kwargs
        )

    def _attend(
        self,
        q,
        kv,
        mask,
        cos,
        neg_sin,
        sdpa_cur_pos=None,
        sdpa_lengths=None,
        selected_kv=None,
        selected_row_offset=0,
    ):
        """SDPA-decode of packed ``q`` ``[1, 1, B, H_local*Dh]`` (or :meth:`_fused_qkv_into_ring`'s
        ``[1, 1, H_local, Dh]``) over the dense K == V ``kv``, output RoPE, then o_a and o_b.

        ``B`` is the users, or one session's ``B`` rows (``kv`` ``[B, 1, Skv, Dh]``, row ``j``'s keys at batch
        ``j``). Exactly one of ``sdpa_cur_pos`` (causal, ``[B]``) / ``mask`` (additive ``[1 or B, 1, 1, Skv]``) /
        ``sdpa_lengths`` (``B == 1``, with ``selected_kv`` / ``selected_row_offset``, see :meth:`_sdpa`) bounds the
        KV axis. ``cos`` / ``neg_sin`` are :meth:`decode`'s. Returns the block's output on packed rows,
        ``[1, 1, B, D]``.
        """
        h, dh = self.local_num_heads, self.head_dim
        sdpa_ready = q.shape[-1] == dh
        batch = 1 if sdpa_ready else _packed_users(q)
        out_mem = _sdpa_decode_output_config(batch, h, dh, self._sdpa_pcfg.compute_with_storage_grid_size)
        if sdpa_ready:
            assert q.memory_config() == out_mem, f"SDPA reads q as {out_mem}, got {q.memory_config()}"
            gathered = q
        elif batch == 1:
            gathered = ttnn.experimental.deepseek.all_gather_for_matmul(q, out_mem.shard_spec.grid)
        else:
            # The gather replicates every row onto every core; SDPA reads row b alone on core b.
            dram = ttnn.to_memory_config(q, ttnn.DRAM_MEMORY_CONFIG)
            one_row_per_core = ttnn.MemoryConfig(
                ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
                ttnn.BufferType.L1,
                ttnn.ShardSpec(out_mem.shard_spec.grid, [1, h * dh], ttnn.ShardOrientation.ROW_MAJOR),
            )
            gathered = ttnn.to_memory_config(dram, one_row_per_core)
            if dram.buffer_address() != q.buffer_address():
                ttnn.deallocate(dram)
        if gathered is not q:
            ttnn.deallocate(q)
        q = ttnn.experimental.view(gathered, [1, batch, h, dh])
        if sdpa_lengths is not None:
            # Fuse inverse RoPE into flash_mqa_decode on Blackhole and write directly to out_mem (core (0,0)),
            # so o_a's all_gather_for_matmul multicasts straight from (0,0) with no separate RoPE or gather.
            if self.device.arch() == ttnn.Arch.BLACKHOLE:
                attn = self._sdpa(
                    q,
                    kv,
                    mask,
                    sdpa_cur_pos,
                    out_mem,
                    sdpa_lengths,
                    selected_kv,
                    selected_row_offset,
                    cos=cos,
                    sin=neg_sin,
                )
            else:
                head_per_core = ttnn.MemoryConfig(
                    ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
                    ttnn.BufferType.L1,
                    ttnn.ShardSpec(
                        ttnn.num_cores_to_corerangeset(
                            h, self._sdpa_pcfg.compute_with_storage_grid_size, row_wise=True
                        ),
                        [1, dh],
                        ttnn.ShardOrientation.ROW_MAJOR,
                    ),
                )
                attn = self._sdpa(
                    q, kv, mask, sdpa_cur_pos, head_per_core, sdpa_lengths, selected_kv, selected_row_offset
                )
                attn = _apply_rope(attn, cos, neg_sin, self.rot, self.rope_dim)
            return self._project_out(attn)
        attn = self._sdpa(q, kv, mask, sdpa_cur_pos, out_mem, sdpa_lengths=sdpa_lengths, selected_kv=selected_kv)
        # One row per core with its heads side by side, so a per-row RoPE table row covers all of them.
        attn = ttnn.experimental.view(attn, [1, 1, batch, h * dh])
        attn = _apply_rope(attn, cos, neg_sin, self.rot, self.rope_dim, head_dim=dh)
        return self._project_out(attn)

    def _project_out(self, attn):
        """Grouped o_a and row-parallel o_b of ``M`` rows of attention ``[1, 1, M, H_local*Dh]`` (RoPE undone),
        ROW_MAJOR height-sharded one row per core -> ``[1, 1, M, D]``. A single row may also arrive as
        ``[1, 1, H_local, Dh]``, one head per core."""
        width = self.local_num_heads * self.head_dim
        m = attn.logical_volume() // width
        in_per_group = width // self.local_o_groups
        oa_dest = ttnn.CoreRangeSet({self.o_a_proj.b_core_grid().bounding_box()})
        if m > 1:
            # all_gather_for_matmul takes a height-sharded input only on one core.
            dram = ttnn.to_memory_config(attn, ttnn.DRAM_MEMORY_CONFIG)
            ttnn.deallocate(attn)
            attn = ttnn.to_memory_config(
                dram, width_sharded_l1_config(m, width, self.device, num_cores=self.local_o_groups, tile_height=1)
            )
            ttnn.deallocate(dram)
        gathered = ttnn.experimental.deepseek.all_gather_for_matmul(attn, oa_dest)
        if gathered is not attn:
            ttnn.deallocate(attn)
        # A row's groups are contiguous, so the replica's [M * groups, K] rows are ordered [M][group],
        # the order batched o_a reads.
        attn = ttnn.experimental.view(gathered, [1, self.local_o_groups, oa_dest.num_cores() * m, in_per_group])
        y = self.o_a_proj(attn)
        y = ttnn.experimental.view(y, [1, 1, y.shape[-2], self.local_o_groups * self.o_lora_rank])
        out = self.o_b_proj(_decode_activation(self.o_b_proj, y))
        if self.tp_size > 1:
            reduced = ttnn.experimental.deepseek.width_sharded_all_reduce(
                out,
                cluster_axis=_tp_cluster_axis(self.device),
                num_links=2,
                topology=CCL_TOPOLOGY,
                max_packet_bytes=_OB_ALLREDUCE_PACKET_BYTES if OB_ALLREDUCE_PACKETS else None,
            )
            ttnn.deallocate(out)
            out = reduced
        return out

    def _compressor_rows(self, tokens, to_dram: bool = True):
        """The compressor's ``kv`` / ``gate`` projections of the packed tokens, DRAM ``[1, 1, M, Dh]``
        each (``gate`` is ``None`` at ratio 1). ``to_dram=False`` leaves them as the matmuls wrote them,
        ROW_MAJOR width-sharded over kv's B cores (the column-split ``comp_proj`` always gives DRAM rows)."""
        m = _packed_users(tokens)
        if self.comp_proj is not None:
            return self._gather_compressor_rows(self.comp_proj(_decode_activation(self.comp_proj, tokens)), m)
        local = tokens
        if self.tp_size > 1:
            # Each rank keeps its K-slice of every replica row, in place on the replica's cores.
            spec = tokens.memory_config().shard_spec
            local = ttnn.mesh_partition(
                tokens,
                dim=-1,
                cluster_axis=_tp_cluster_axis(self.device),
                memory_config=ttnn.MemoryConfig(
                    ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
                    ttnn.BufferType.L1,
                    ttnn.ShardSpec(spec.grid, [spec.shape[0], spec.shape[1] // self.tp_size], spec.orientation),
                ),
            )
        rows = [self.comp_kv_proj(_decode_activation(self.comp_kv_proj, local))]
        if self.compress_ratio > 1:
            rows.append(self.comp_gate_proj(_decode_activation(self.comp_gate_proj, local)))
        if local is not tokens:
            ttnn.deallocate(local)
            rows = [self._tp_sum_rows(x, m) for x in rows]
        if to_dram:
            rows = [
                ttnn.reshape(ttnn.to_memory_config(x, ttnn.DRAM_MEMORY_CONFIG), [1, 1, m, self.head_dim]) for x in rows
            ]
        return rows[0], rows[1] if len(rows) > 1 else None

    def _gather_compressor_rows(self, local, m: int, interleaved: bool = False):
        """``kv`` / ``gate`` DRAM ``[1, 1, M, Dh]`` (``gate`` ``None`` at ratio 1) from each rank's ``comp_proj``
        columns ``local`` ``[M, Dh / TP]`` of kv, then of gate: gathered, a row is every rank's kv columns and
        gate columns interleaved. Deallocates ``local`` unless it is ``fused_comp_row``. ``interleaved`` (one row,
        ratio > 1, TP > 1) returns that gathered row as both, for ``compress_pool_decode``'s ``kv_gate_interleave``
        (:meth:`_comp_interleave`) to read in place."""
        owned = local is not self.fused_comp_row
        rows = local
        if local.memory_config().buffer_type != ttnn.BufferType.DRAM:
            rows = ttnn.to_memory_config(local, ttnn.DRAM_MEMORY_CONFIG)
            ttnn.deallocate(local)
        rows = ttnn.reshape(rows, [1, 1, m, rows.shape[-1]])
        if self.tp_size > 1:
            gathered = ttnn.all_gather(
                rows,
                dim=3,
                cluster_axis=_tp_cluster_axis(self.device),
                num_links=1,
                topology=CCL_TOPOLOGY,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            if owned:
                ttnn.deallocate(rows)
            rows, owned = gathered, True
        if self.compress_ratio == 1:
            return ttnn.reshape(rows, [1, 1, m, self.head_dim]), None
        cols = self.head_dim // self.tp_size
        if interleaved:
            assert m == 1 and self.tp_size > 1 and owned, "the interleaved row is one row of the gathered rows"
            return rows, rows
        pairs = ttnn.reshape(rows, [1, m * self.tp_size, 2, cols])
        kv, gate = (
            ttnn.reshape(ttnn.slice(pairs, [0, 0, i, 0], [1, m * self.tp_size, i + 1, cols]), [1, 1, m, self.head_dim])
            for i in (0, 1)
        )
        if owned:
            ttnn.deallocate(rows)
        return kv, gate

    def _tp_sum_rows(self, partial, m: int):
        """Sum a row-parallel projection's ``[M, N]`` partials over the TP ranks, keeping ``partial``'s layout."""
        if m == 1:
            summed = ttnn.experimental.deepseek.width_sharded_all_reduce(
                partial, cluster_axis=_tp_cluster_axis(self.device), num_links=2, topology=CCL_TOPOLOGY
            )
            ttnn.deallocate(partial)
            return summed
        # width_sharded_all_reduce keeps a scratch for as long as its program is cached, and a block's
        # does not fit L1_SMALL (see Engram's wkv); several rows reduce as DRAM tiles instead.
        rows_dram = ttnn.to_memory_config(partial, ttnn.DRAM_MEMORY_CONFIG)
        tiles = ttnn.to_layout(rows_dram, ttnn.TILE_LAYOUT)
        ttnn.deallocate(rows_dram)
        summed = ttnn.all_reduce(tiles, cluster_axis=_tp_cluster_axis(self.device), num_links=2, topology=CCL_TOPOLOGY)
        ttnn.deallocate(tiles)
        summed_rows = ttnn.to_layout(summed, ttnn.ROW_MAJOR_LAYOUT)
        ttnn.deallocate(summed)
        out = ttnn.to_memory_config(summed_rows, partial.memory_config())
        ttnn.deallocate(summed_rows)
        ttnn.deallocate(partial)
        return out

    def _comp_interleave(self) -> int:
        """``compress_pool_decode``'s ``kv_gate_interleave`` for :meth:`_gather_compressor_rows`' gathered row: each
        rank's kv columns, then its gate's (0 where the row is not read in place)."""
        if not COMP_INTERLEAVED_POOL or self.compress_ratio == 1 or self.tp_size == 1:
            return 0
        return self.head_dim // self.tp_size

    def _pooled_latent(
        self,
        kv,
        gate,
        scache,
        win_slot,
        pool: bool,
        cos_win,
        sin_win,
        entry,
        page_row,
        dense: bool,
        dense_entry,
        interleave: int = 0,
        prev_slot=None,
    ):
        """:meth:`_latent` of one row of one session as ``compress_pool_decode``, which also RoPEs the closed group:
        ``(latent, row)``, the pre-RoPE latent (TILE DRAM ``[1, 1, 1, Dh]``) and its RoPE'd row (ROW_MAJOR DRAM),
        else ``(None, None)``. ``kv`` / ``gate`` are :meth:`_compressor_rows` of the row, DRAM or sharded.

        With :data:`FUSED_POOL_WRITES` a pooling step also does the select's writes of the closed group (what
        :meth:`_write_index_key` and :meth:`_write_entries` do): its index key into ``idx_key_cache`` row ``entry``
        (and ``scache.new_key_row``), and with ``dense_entry`` its row into ``dense_kv`` and, when ``dense``,
        ``comp_kv``. ``interleave``: ``kv`` is :meth:`_gather_compressor_rows`' gathered row, gate's columns
        interleaved per rank (``gate`` is the same tensor).
        """
        windows = {}
        if self.compress_ratio > 1:
            assert (
                scache.win_kv.shape[2] == self.compress_ratio or prev_slot is not None
            ), "a window deeper than the ratio pairs through prev_slot"
            windows = dict(gate=gate, win_kv=scache.win_kv, win_gate=scache.win_gate, win_slot=win_slot)
            if prev_slot is not None:
                windows["prev_slot"] = prev_slot
        writes = {}
        if pool:
            writes = dict(cos=cos_win, sin=sin_win)
        if pool and FUSED_POOL_WRITES:
            writes.update(
                index_wk=self.index_wk.weight,
                index_norm_weight=self.index_k_norm.weight,
                idx_key_cache=scache.idx_key_cache,
                page_table=scache.idx_page_table,
                entry=entry,
                page_row=page_row,
                key_row=scache.new_key_row,
            )
            if dense_entry is not None:
                writes.update(dense_kv=scache.dense_kv, dense_entry=dense_entry)
                if dense:
                    writes.update(comp_kv=scache.comp_kv)
        outs = ttnn.experimental.deepseek.compress_pool_decode(
            kv,
            self.comp_norm_weight,
            epsilon=self.eps,
            do_pool=pool,
            kv_gate_interleave=interleave,
            **windows,
            **writes,
        )
        return (outs[0], outs[1]) if pool else (None, None)

    def _latent(self, kv, gate, scache, win_slot, pool: bool, win_prev=None, win_offset=None):
        """Pre-RoPE compressed latent ``[1, 1, 1, Dh]`` of the group this step closes, else ``None``.

        ``kv`` / ``gate`` are one row of :meth:`_compressor_rows`.
        ``win_prev`` (a window deeper than the ratio) is the one-hot ``[1, 1, 1, rows]`` of the previous
        position's window slot: the pool pairs that row with this step's own.
        ``win_offset`` (INT32 ``[1]``) is the first window row of the session's slot, already folded
        into ``win_slot``; the pool reads the slot through ``win_view_kv`` / ``win_view_gate``.
        """
        if self.compress_ratio > 1:
            kv_row, gate_row = _one_row_per_user(kv), _one_row_per_user(gate)
            _update_cache_at(scache.win_kv, kv_row, win_slot)
            _update_cache_at(scache.win_gate, gate_row, win_slot)
            if not pool:
                return None
            windows = (scache.win_kv, scache.win_gate)
            if win_offset is not None:
                rows = scache.win_view_kv.shape[2]
                for view, win in zip((scache.win_view_kv, scache.win_view_gate), windows):
                    ttnn.fill_cache(view, win, 0, input_row_offset_tensor=win_offset, num_input_rows=rows)
                windows = (scache.win_view_kv, scache.win_view_gate)
            # softmax over a pair is sigmoid of the difference; a softmax over the 2-row
            # window axis would run into its tile padding.
            if win_prev is not None:
                # One-hot products are exact.
                k0, g0 = (ttnn.matmul(win_prev, w, compute_kernel_config=_HIFI4) for w in windows)
                k1, g1 = (ttnn.to_layout(x, ttnn.TILE_LAYOUT) for x in (kv, gate))
                w0 = ttnn.sigmoid(ttnn.subtract(g0, g1))
                kv = ttnn.add(k1, ttnn.multiply(w0, ttnn.subtract(k0, k1)))
            else:
                assert (
                    win_offset is not None or scache.win_kv.shape[2] == self.compress_ratio
                ), "a window deeper than the ratio pairs through win_prev"
                # Row 1 of a tiled window would slice through untilize / tilize on one core; [1, -1] and
                # [0, 1] products read rows 0 - 1 and row 1 in place, exact with fp32 accumulation.
                diff, second = self.pool_rows[windows[0].shape[2]]
                k_win, g_win = windows
                w0 = ttnn.sigmoid(ttnn.matmul(diff, g_win, compute_kernel_config=_HIFI4))
                k1 = ttnn.matmul(second, k_win, compute_kernel_config=_HIFI4)
                kv = ttnn.add(k1, ttnn.multiply(w0, ttnn.matmul(diff, k_win, compute_kernel_config=_HIFI4)))
        return self.comp_norm(kv)

    def _latent_rows(self, kv, gate, scache, win_slot, pool_rows: tuple, win_prev=None):
        """:meth:`_latent` for ``T`` consecutive rows: the pre-RoPE latents ``[1, 1, n, Dh]`` of the ``n``
        groups that rows ``pool_rows`` close, in row order, else ``None``.

        ``kv`` / ``gate`` are :meth:`_compressor_rows` of the ``T`` rows; ``win_slot`` is ``[T]``. ``win_prev``
        (a window deeper than the ratio) is the one-hot ``[1, 1, 1, rows]`` of the window slot of the position
        before row 0. The window ends as ``T`` single-row steps leave it.
        """
        if self.compress_ratio == 1:
            assert pool_rows == tuple(range(kv.shape[-2])), "at ratio 1 every row closes its group"
            return self.comp_norm(kv)
        t, dh = kv.shape[-2], self.head_dim
        windows = (scache.win_kv, scache.win_gate)
        # Row 0 may close the group the previous step opened; read that row before the writes.
        if win_prev is not None:
            prevs = [
                ttnn.to_layout(ttnn.matmul(win_prev, w, compute_kernel_config=_HIFI4), ttnn.ROW_MAJOR_LAYOUT)
                for w in windows
            ]
        else:
            assert (
                scache.win_kv.shape[2] == self.compress_ratio
            ), "a window deeper than the ratio pairs through win_prev"
            prevs = [ttnn.to_layout(ttnn.slice(w, [0, 0, 0, 0], [1, 1, 1, dh]), ttnn.ROW_MAJOR_LAYOUT) for w in windows]
        rows = [_rows_on_one_core(kv), _rows_on_one_core(gate)]
        # A slot named twice keeps the later row, as the single-row steps would.
        for win, row in zip(windows, rows):
            ttnn.experimental.paged_update_cache(win, row, update_idxs_tensor=win_slot)
        for row in rows:
            ttnn.deallocate(row)
        if not pool_rows:
            return None
        first, n = pool_rows[0], len(pool_rows)
        assert pool_rows == tuple(range(first, t, 2)), f"ratio-2 groups close every other row, got {pool_rows}"
        # Closing row j pairs xs[j] (the row before it) with xs[j + 1] (itself).
        pairs = []
        for prev, x in zip(prevs, (kv, gate)):
            xs = ttnn.concat([prev, x], dim=2)
            ttnn.deallocate(prev)
            for start in (first, first + 1):
                pick = ttnn.slice(xs, [0, 0, start, 0], [1, 1, start + 2 * n - 1, dh], [1, 1, 2, 1])
                pairs.append(ttnn.to_layout(pick, ttnn.TILE_LAYOUT))
            ttnn.deallocate(xs)
        k0, k1, g0, g1 = pairs
        w0 = ttnn.sigmoid(ttnn.subtract(g0, g1))
        return self.comp_norm(ttnn.add(k1, ttnn.multiply(w0, ttnn.subtract(k0, k1))))

    def _write_causal_rows(self, kv, copies, ring_rows) -> None:
        """Write row ``i`` of ``kv`` ``[1, 1, T, Dh]`` (ROW_MAJOR, on one core) into ring copy ``j`` of
        ``copies`` ``[T, 1, Skv, Dh]`` (TILE) at row ``ring_rows[j * T + i]``, ``-1`` skipping it: copy ``j``
        then holds rows ``0 .. j`` in their slots and the older keys in the rest."""
        t = kv.shape[-2]
        grid = ttnn.num_cores_to_corerangeset(t, self.device.compute_with_storage_grid_size(), row_wise=True)
        # paged_update_cache takes copy j's rows on core j.
        replicas = ttnn.experimental.deepseek.all_gather_for_matmul(kv, grid)
        ttnn.experimental.paged_update_cache(
            copies, ttnn.experimental.view(replicas, [1, t, t, kv.shape[-1]]), update_idxs_tensor=ring_rows
        )
        ttnn.deallocate(replicas)

    def _write_index_key(self, latent, cos_win, sin_win, scache, entry, page_row=None, multi_row=False) -> None:
        """``k_norm(wk(latent))``, RoPE'd at the groups' positions, into index-key rows ``entry`` (logical,
        through row ``page_row`` of ``idx_page_table`` when given). ``latent`` is ``[1, 1, n, Dh]``, ``entry``
        ``[n]``. ``multi_row`` (a ``T``-row step) keeps the keys for other stages in ``scache.new_key_rows``."""
        k = self.index_k_norm(self.index_wk(ttnn.to_memory_config(latent, ttnn.DRAM_MEMORY_CONFIG)))
        k = _apply_rope(k, cos_win, sin_win, self.rot, self.rope_dim)
        if scache.new_key_row is not None:
            if multi_row:
                scache.new_key_rows = ttnn.clone(ttnn.to_memory_config(k, ttnn.DRAM_MEMORY_CONFIG))
            else:
                _stash_row(k, scache.new_key_row)
        k = _rows_on_one_core(k)
        ttnn.experimental.paged_update_cache(
            scache.idx_key_cache,
            k,
            update_idxs_tensor=entry,
            page_table=scache.idx_page_table,
            page_table_row_tensor=page_row,
        )
        ttnn.deallocate(k)

    def _write_received_key(self, scache, entry, page_row=None, multi_row=False) -> None:
        """Write the index key another stage's kv source sent (``scache.new_key_row``) into row ``entry``;
        ``multi_row``: the ``n`` keys of ``scache.new_key_rows`` into rows ``entry`` ``[n]``."""
        received = scache.new_key_rows if multi_row else scache.new_key_row
        k = _rows_on_one_core(received) if multi_row else _one_row_per_user(received)
        ttnn.experimental.paged_update_cache(
            scache.idx_key_cache,
            k,
            update_idxs_tensor=entry,
            page_table=scache.idx_page_table,
            page_table_row_tensor=page_row,
        )
        if k.buffer_address() != received.buffer_address():
            ttnn.deallocate(k)

    def _write_entries(self, row, scache, entry, dense_entry, page_row=None, comp_kv=True) -> None:
        """Write the RoPE'd compressed rows ``row`` ``[1, 1, n, Dh]`` into ``dense_kv`` rows ``dense_entry``
        ``[n]`` (``-1`` skips a row) and, with ``comp_kv``, into ``comp_kv`` at logical entries ``entry``
        ``[n]`` (through row ``page_row`` of ``idx_page_table``): a dense select's part of the select op."""
        rows = _rows_on_one_core(row)
        if comp_kv:
            ttnn.experimental.paged_update_cache(
                scache.comp_kv,
                rows,
                update_idxs_tensor=entry,
                page_table=scache.idx_page_table,
                page_table_row_tensor=page_row,
            )
        ttnn.experimental.paged_update_cache(scache.dense_kv, rows, update_idxs_tensor=dense_entry)
        if rows.buffer_address() != row.buffer_address():
            ttnn.deallocate(rows)

    def decode(
        self,
        hidden: ttnn.Tensor,
        cos: ttnn.Tensor,
        sin: ttnn.Tensor,
        neg_sin: ttnn.Tensor,
        scache: _StaticLayerCache,
        sliding_pos: ttnn.Tensor,
        sdpa_cur_pos: ttnn.Tensor | None = None,
        mask: ttnn.Tensor | None = None,
        sdpa_lengths: ttnn.Tensor | None = None,
        cos_win: ttnn.Tensor | None = None,
        sin_win: ttnn.Tensor | None = None,
        win_slot: ttnn.Tensor | None = None,
        entry: ttnn.Tensor | None = None,
        index_pos: ttnn.Tensor | None = None,
        pool: bool = False,
        select: bool = False,
        received_entry: ttnn.Tensor | None = None,
        win_prev: ttnn.Tensor | None = None,
        candidates: bool = False,
        build_pool: bool = False,
        split_keys: bool | None = None,
        page_row: ttnn.Tensor | None = None,
        ring_offset: ttnn.Tensor | None = None,
        win_offset: ttnn.Tensor | None = None,
        ring_rows: ttnn.Tensor | None = None,
        pool_rows: tuple = (),
        dense: bool = False,
        dense_entry: ttnn.Tensor | None = None,
        dense_offset: ttnn.Tensor | None = None,
        tokens: ttnn.Tensor | None = None,
        dense_fill: bool = False,
        prev_slot: ttnn.Tensor | None = None,
    ) -> ttnn.Tensor:
        """One decode step: ``hidden`` ``[B, S, 1, D]`` -> the block's output, same shape.

        ``S > 1`` (``B == 1``) steps one session's ``S`` consecutive positions at once: row ``j`` is position
        ``p + j`` and sees what a single-row step at ``p + j`` would after rows ``0 .. j - 1``, so the output and
        every cache equal ``S`` single-row steps (up to bf16), e.g. a DSpark verify of ``[t, d1 .. d(S-1)]``.
        ``hidden`` is ROW_MAJOR, width-sharded in L1 with all ``S`` rows on every core. Each row attends its own
        copy of the ring with the slots of rows ``0 .. j`` replaced (``ring_rows``, see :meth:`_write_causal_rows`),
        and a compressed layer reads row ``j``'s ``[ring | selected]`` from ``scache.sel_tile_rows``. Such a
        step needs one session's dense caches and has no two-level select; its cross-stage rows go through
        ``scache.new_kv_rows`` / ``new_key_rows`` (``received_entry`` ``[n]`` on the receiving stage).

        The arguments are what :meth:`decode_inputs` builds for a position (``rows=S`` for ``S > 1``,
        where ``pool_rows`` replaces ``pool``). ``pool`` closes a compressor group (``cos_win`` /
        ``sin_win`` its RoPE row, ``entry`` its index); ``select`` re-selects the top-k rows. Exactly
        one of ``sdpa_cur_pos`` / ``mask`` / ``sdpa_lengths`` (one row of one user: INT32 ``[..., 2]``,
        the valid ring rows and selected rows, then with several sessions ``ring_offset``) bounds the KV
        axis. ``received_entry`` (an index source on a stage without its kv
        source, on a step the source pooled) writes the rows in ``scache.new_kv_row`` /
        ``new_key_row`` at that index before selecting. ``win_prev`` (speculative decode, whose ratio > 1
        windows are deeper than the ratio, see :class:`DeepSeekV41LayerCache`) is the bf16 one-hot
        ``[1, 1, 1, rows]`` of the window slot of position ``pos - 1``, which ``win_slot`` (``pos % rows``)
        no longer implies; a kv source needs it whenever its first row closes a group.
        ``candidates`` makes the select two-level and ``build_pool`` has a consumer build the pool
        first; ``split_keys`` splits its keys over the ranks, ``None`` as the indexer is set (see
        :meth:`DeepSeekV41Indexer.select_kv`).

        ``page_row`` (INT32 ROW_MAJOR ``[1]``) is the session's slot, its row of every ``idx_page_table``
        (0 with one session). Several sessions (see :class:`DeepSeekV41LayerCache`): ``ring_offset`` /
        ``win_offset`` are the first rows of its slot in ``kv`` and in ``win_kv`` / ``win_gate``.
        ``sliding_pos`` and ``win_slot`` already include those offsets, and ``entry`` stays the
        session's logical row.

        ``dense`` (one row, while the group has at most ``index_topk`` entries) selects every entry: SDPA attends the
        session's ``dense_kv`` rows in place, from row ``sdpa_lengths[3]`` (the slot's first row; absent with one
        session's ``dense_kv``), so ``dense_kv`` must already hold this step's entry. With ``select`` the closed
        group's row goes into ``comp_kv`` and ``dense_kv`` instead of being scored. ``dense_entry`` (INT32, one per
        ``entry``, or per ``received_entry``) is the ``dense_kv`` row of each entry this step writes: the slot's first
        row plus the entry, ``-1`` from ``index_topk`` on. Without it no step writes ``dense_kv``. ``dense_fill``
        (with ``select``) also copies the slot's rows (from row ``dense_offset``, INT32 ``[1]``; row 0 when ``None``)
        into ``sel_tile``, for a later stage that attends ``sel_tile`` without a ``dense_kv`` of its own; a step
        without ``sdpa_lengths`` always copies them, since it attends ``sel_tile``.
        """
        b, s, _, d = hidden.shape
        assert (
            sdpa_lengths is None or ring_offset is None or sdpa_lengths.shape[-1] >= 3
        ), "with several sessions sdpa_lengths carries the ring's first row"
        if s > 1:
            assert b == 1, f"S > 1 steps the rows of one session, got B == {b}"
            assert s <= self.window, f"{s} rows would overwrite each other's ring slots"
            assert ring_offset is None and win_offset is None, "several sessions' rings decode one row at a time"
            assert ring_rows is not None, "decode_inputs(..., rows=S) builds the rows' ring copies"
        fused = self.fused_qkv and b == 1 and s == 1 and fused_qkv_step(select, dense)
        assert fused or not self.fused_prefetch_queued, "attention_qkv_decode's slabs were queued for a one-row step"
        token_grid = _FUSED_QKV_GRID if fused else self._decode_activation_grid()
        if tokens is None:
            tokens = ttnn.experimental.deepseek.all_gather_for_matmul(_pack_tokens(hidden), token_grid)
        else:
            # The attention hyper-connection already multicast the row onto token_replica_grid().
            assert tokens.shape[-2] == token_grid.num_cores() * b * s, (tokens.shape, token_grid)
        if self.compress_ratio == 0:
            if fused:
                q = self._fused_qkv_into_ring(tokens, cos, sin, scache.kv, sliding_pos)
                ttnn.deallocate(tokens)
            else:
                q, kv, q_a = self._qkv(tokens, cos, sin)
                ttnn.deallocate(q_a)
                ttnn.deallocate(tokens)
                if s > 1:
                    rings = ttnn.repeat(scache.kv, ttnn.Shape([s, 1, 1, 1]))
                    self._write_causal_rows(kv, rings, ring_rows)
                    ttnn.experimental.paged_update_cache(scache.kv, kv, update_idxs_tensor=sliding_pos)
                    ttnn.deallocate(kv)
                    out = self._attend(q, rings, None, cos, neg_sin, sdpa_cur_pos=sdpa_cur_pos)
                    ttnn.deallocate(rings)
                    return ttnn.reshape(out, [b, s, 1, d])
                if b > 1:
                    kv = _one_row_per_user(kv)
                _update_cache_at(scache.kv, kv, sliding_pos)
                ttnn.deallocate(kv)
            ring = scache.kv
            if ring_offset is not None and sdpa_lengths is None:
                ring = scache.ring_view
                ttnn.fill_cache(ring, scache.kv, 0, input_row_offset_tensor=ring_offset, num_input_rows=ring.shape[2])
            out = self._attend(q, ring, None, cos, neg_sin, sdpa_cur_pos=sdpa_cur_pos, sdpa_lengths=sdpa_lengths)
            return ttnn.reshape(out, [b, s, 1, d])
        assert b == 1, "fused_lightning_select_kv decodes one user"
        if s > 1:
            assert not candidates, "S > 1 selects one level"
            stride = self.window + self.index_topk
            assert (
                scache.sel_tile_rows is not None and scache.sel_tile_rows.shape[2] == s * stride
            ), f"build_decode_caches(..., verify_rows={s}) holds this step's selections"
        latent = roped = None
        pool_writes = False
        # A speculative window (deeper than the ratio) pairs through prev_slot, the window slot of pos - 1.
        pooled_step = (
            s == 1
            and (win_prev is None or prev_slot is not None)
            and (win_offset is None or (SLOTTED_FUSED_POOL and prev_slot is not None))
            and self.device.arch() == ttnn.Arch.BLACKHOLE
        )
        # attention_qkv_decode computes the compressor's columns of the row too; they are pooled after it.
        comp_in_qkv = fused and pooled_step and self.fused_comp_row is not None
        if self.is_kv_source and not comp_in_qkv:
            # V4 marks its CSA/HCA compressor's decode the same way; V4.1 inlines the compressor
            # into this method, so without this the whole compressed path is one ATTENTION blob.
            with _region("COMPRESSOR"):
                if pooled_step:
                    kv, gate = self._compressor_rows(tokens, to_dram=False)
                    assert select or not pool, "a closed group is written by the select that follows it"
                    latent, roped = self._pooled_latent(
                        kv,
                        gate,
                        scache,
                        win_slot,
                        pool,
                        cos_win,
                        sin_win,
                        entry,
                        page_row,
                        dense,
                        dense_entry,
                        prev_slot=prev_slot,
                    )
                    pool_writes = pool and FUSED_POOL_WRITES
                elif s == 1:
                    kv, gate = self._compressor_rows(tokens)
                    latent = self._latent(kv, gate, scache, win_slot, pool, win_prev, win_offset=win_offset)
                else:
                    kv, gate = self._compressor_rows(tokens)
                    latent = self._latent_rows(kv, gate, scache, win_slot, pool_rows, win_prev)
        assert select or not candidates, "candidates are a select mode"
        if fused:
            # A scoring select's indexer reads q_a; the op hands it over as q_a * gamma (see FUSED_SELECT_QKV).
            q_a = self._q_a_output() if select and not dense else None
            q = self._fused_qkv_into_ring(tokens, cos, sin, scache.kv, sliding_pos, comp=comp_in_qkv, q_a_out=q_a)
            if comp_in_qkv:
                with _region("COMPRESSOR"):
                    interleave = self._comp_interleave()
                    kv, gate = self._gather_compressor_rows(self.fused_comp_row, 1, interleaved=bool(interleave))
                    assert select or not pool, "a closed group is written by the select that follows it"
                    latent, roped = self._pooled_latent(
                        kv,
                        gate,
                        scache,
                        win_slot,
                        pool,
                        cos_win,
                        sin_win,
                        entry,
                        page_row,
                        dense,
                        dense_entry,
                        interleave=interleave,
                        prev_slot=prev_slot,
                    )
                    if interleave:
                        gate = None
                    pool_writes = pool and FUSED_POOL_WRITES
        else:
            q, kv, q_a = self._qkv(tokens, cos, sin)
            if s == 1:
                _update_cache_at(scache.kv, kv, sliding_pos)
                ttnn.deallocate(kv)
        assert latent is None or select, "a closed group is written by the select that follows it"
        assert received_entry is None or (select and latent is None), "received rows are written by a non-source select"
        assert not dense or (s == 1 and not candidates), "a dense select is a one-row, one-level select"
        assert not dense or scache.dense_kv is not None, "a dense step attends dense_kv"
        assert (
            not dense
            or sdpa_lengths is None
            or scache.dense_kv.shape[2] == self.index_topk
            or sdpa_lengths.shape[-1] >= 4
        ), "with several sessions' dense_kv, sdpa_lengths carries the slot's first dense_kv row"
        if select:
            if not dense:
                # The select runs on the whole grid; keep q out of its L1 until SDPA.
                q_l1 = q.memory_config()
                q = ttnn.to_memory_config(q, ttnn.DRAM_MEMORY_CONFIG)
            row = None
            if latent is not None:
                if not pool_writes:
                    self._write_index_key(latent, cos_win, sin_win, scache, entry, page_row, multi_row=s > 1)
                row = roped if roped is not None else _apply_rope(latent, cos_win, sin_win, self.rot, self.rope_dim)
                if scache.new_kv_row is not None:
                    if s == 1:
                        _stash_row(row, scache.new_kv_row)
                    else:
                        scache.new_kv_rows = ttnn.clone(ttnn.to_memory_config(row, ttnn.DRAM_MEMORY_CONFIG))
            elif received_entry is not None:
                self._write_received_key(scache, received_entry, page_row, multi_row=s > 1)
                row, entry = (scache.new_kv_row if s == 1 else scache.new_kv_rows), received_entry
            assert not dense or row is None or dense_entry is not None, "a dense select writes its row's comp_kv entry"
            if row is not None and dense_entry is not None and not pool_writes:
                # The select op writes new_row into comp_kv itself.
                self._write_entries(row, scache, entry, dense_entry, page_row, comp_kv=dense)
            if dense:
                if dense_fill or sdpa_lengths is None:
                    ttnn.fill_cache(
                        scache.sel_tile,
                        scache.dense_kv,
                        0,
                        update_idx=self.window,
                        input_row_offset_tensor=dense_offset,
                        num_input_rows=self.index_topk if dense_offset is not None else 0,
                    )
            else:
                self.indexer.select_kv(
                    tokens,
                    q_a,
                    cos,
                    sin,
                    scache,
                    index_pos,
                    new_row=row,
                    new_row_index=entry,
                    candidates=candidates,
                    build_pool=build_pool,
                    page_row=page_row,
                    split_keys=split_keys,
                )
            if latent is not None:
                ttnn.deallocate(row)
            if s > 1:
                # _attend reshards the rows one per core from DRAM.
                ttnn.tilize(scache.sel_kv_rows, output_tensor=scache.sel_tile_rows)
            elif not dense:
                ttnn.tilize(scache.sel_kv, output_tensor=scache.sel_tile)
                q = ttnn.to_memory_config(q, q_l1)
        if q_a is not None:
            ttnn.deallocate(q_a)
        ttnn.deallocate(tokens)
        if s > 1:
            sel = ttnn.experimental.view(scache.sel_tile_rows, [s, 1, stride, self.head_dim])
            # Every row's copy starts from the ring before this step.
            for j in range(s):
                ttnn.fill_cache(sel, scache.kv, j)
            self._write_causal_rows(kv, sel, ring_rows)
            ttnn.experimental.paged_update_cache(scache.kv, kv, update_idxs_tensor=sliding_pos)
            ttnn.deallocate(kv)
            out = self._attend(q, sel, mask, cos, neg_sin, sdpa_cur_pos=sdpa_cur_pos)
            return ttnn.reshape(out, [b, s, 1, d])
        if sdpa_lengths is not None:
            selected, offset = (scache.dense_kv, 0) if dense else (scache.sel_tile, self.window)
            out = self._attend(
                q,
                scache.kv,
                None,
                cos,
                neg_sin,
                sdpa_lengths=sdpa_lengths,
                selected_kv=selected,
                selected_row_offset=offset,
            )
            return ttnn.reshape(out, [b, s, 1, d])
        if ring_offset is None:
            ttnn.fill_cache(scache.sel_tile, scache.kv, 0)
        else:
            ttnn.fill_cache(
                scache.sel_tile, scache.kv, 0, input_row_offset_tensor=ring_offset, num_input_rows=self.window
            )
        out = self._attend(q, scache.sel_tile, mask, cos, neg_sin, sdpa_cur_pos=sdpa_cur_pos)
        return ttnn.reshape(out, [b, s, 1, d])

    # -- DSpark verify blocks: R consecutive positions of one session in (R, 32) tiles (see BRIEF's contract) -- #
    def enable_block(self, rows: int) -> None:
        """Allocate what :meth:`decode_block` keeps per layer for ``rows``-row blocks (before any trace capture): the
        compressor's block of this rank's columns (a kv source)."""
        self.block_rows = rows
        self.fused_comp_block = None
        if self.is_kv_source and self.fused_comp_row is not None:
            self.fused_comp_block = ttnn.from_torch(
                torch.zeros(1, 1, rows, self.fused_comp_row.shape[-1]),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                tile=ttnn.Tile((rows, ttnn.TILE_SIZE)),
                device=self.device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=ttnn.ReplicateTensorToMesh(self.device) if self.tp_size > 1 else None,
            )

    def block_q_memory_config(self, rows: int) -> ttnn.MemoryConfig:
        """attention_qkv_decode's q of a block, as flash_mqa_decode reads it: ROW_MAJOR ``[H * R, Dh]`` head-major,
        32 rows per core over the first cores of row 0."""
        per_core = ttnn.TILE_SIZE
        ncores = self.local_num_heads * rows // per_core
        grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(ncores - 1, 0))})
        return ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(grid, [per_core, self.head_dim], ttnn.ShardOrientation.ROW_MAJOR),
        )

    def block_out_memory_config(self, rows: int) -> ttnn.MemoryConfig:
        """flash_mqa_decode's block output: the ``(R, 32)`` block ``[R, H * Dh]`` on core (0, 0), where o_a's
        all_gather_for_matmul reads it."""
        core = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))})
        return ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(core, [rows, self.local_num_heads * self.head_dim], ttnn.ShardOrientation.ROW_MAJOR),
        )

    def _commit_rows_config(self, rows: int) -> ttnn.MemoryConfig:
        """The block's new kv rows as ``paged_update_cache`` takes them: ROW_MAJOR ``[R, Dh]`` on one core."""
        grid = ttnn.num_cores_to_corerangeset(1, self.device.compute_with_storage_grid_size(), row_wise=True)
        return ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(grid, [rows, self.head_dim], ttnn.ShardOrientation.ROW_MAJOR),
        )

    def _project_out_block(self, attn):
        """:meth:`_project_out` of an ``(R, 32)`` block ``[1, 1, R, H_local * Dh]`` on core (0, 0) -> the all-reduced
        ``(R, 32)`` block ``[1, 1, R, D]``, width-sharded over o_b's cores."""
        rows = attn.shape[-2]
        width = self.local_num_heads * self.head_dim
        in_per_group = width // self.local_o_groups
        oa_dest = ttnn.CoreRangeSet({self.o_a_proj.b_core_grid().bounding_box()})
        # The block's [R, groups * K] in (R, 32) tiles is groups runs of K / 32 tiles: the gather labels its replica
        # as batched o_a's A, [1, groups, cores * R, K] with shard [groups * R, K] (same bytes).
        gathered = ttnn.experimental.deepseek.all_gather_for_matmul(attn, oa_dest, num_groups=self.local_o_groups)
        ttnn.deallocate(attn)
        assert gathered.shape[-1] == in_per_group and gathered.shape[1] == self.local_o_groups, gathered.shape
        y = self.o_a_proj(gathered)
        ttnn.deallocate(gathered)
        y = ttnn.experimental.view(y, [1, 1, y.shape[-2], self.local_o_groups * self.o_lora_rank])
        out = self.o_b_proj(y)
        ttnn.deallocate(y)
        if self.tp_size > 1:
            reduced = ttnn.experimental.deepseek.width_sharded_all_reduce(
                out, cluster_axis=_tp_cluster_axis(self.device), num_links=2, topology=CCL_TOPOLOGY
            )
            ttnn.deallocate(out)
            out = reduced
        return out

    def decode_block(
        self,
        tokens: ttnn.Tensor,
        scache: _StaticLayerCache,
        *,
        cos: ttnn.Tensor,
        sin: ttnn.Tensor,
        neg_sin: ttnn.Tensor,
        staging: ttnn.Tensor,
        lengths: ttnn.Tensor,
        ring_slots: ttnn.Tensor,
        cos_win: ttnn.Tensor | None = None,
        sin_win: ttnn.Tensor | None = None,
        win_slot: ttnn.Tensor | None = None,
        prev_slot: ttnn.Tensor | None = None,
        start_odd: bool = False,
        entry: ttnn.Tensor | None = None,
        dense_entry: ttnn.Tensor | None = None,
        page_row: ttnn.Tensor | None = None,
        commit_rows: ttnn.Tensor | None = None,
        dense: bool = True,
        cos_row: ttnn.Tensor | None = None,
        sin_row: ttnn.Tensor | None = None,
        index_pos: ttnn.Tensor | None = None,
        candidates: bool = False,
        build_pool: bool = False,
        split_keys: bool | None = None,
        batch: bool = False,
        page_rows: ttnn.Tensor | None = None,
        select_pos: list | None = None,
        select_page_rows: list | None = None,
        select_pos_rows: ttnn.Tensor | None = None,
        select_page_rows_tensor: ttnn.Tensor | None = None,
    ) -> ttnn.Tensor:
        """One verify block of ``R`` rows (positions ``p .. p + R - 1`` of one session) through this layer's
        attention; returns its all-reduced output, the ``(R, 32)`` block ``[1, 1, R, D]``.

        ``tokens`` is the ``(R, 32)`` replica of the block's (normed) rows on attention_qkv_decode's grid (ATTN_HC's
        ``collapsed_replica_grid``). ``cos`` / ``sin`` / ``neg_sin`` are ``(R, 32)`` ``[1, 1, R, Rd]``, row ``j`` at
        ``p + j``. The new kv rows go into ``staging`` (``[1, 1, 32, Dh]`` TILE, rows past R finite); flash_mqa_decode
        reads the ring (positions <= p - 1) and them, bounded per row by ``lengths`` INT32 ``[1, 1, 1, 4 + R]``
        (``[p, 0, 0, 0, n_0 .. n_{R-1}]``, ``n_j`` the selected rows), and then the rows are committed into the ring
        at ``ring_slots`` INT32 ``[R]``. A compressed layer attends its group's ``dense_kv`` when ``dense``, or its
        per-row selections in ``scache.sel_tile_rows`` (filled by :meth:`DeepSeekV41Indexer.select_kv` on the index
        source layer); its kv source first closes the block's groups with compress_pool_decode (``win_slot`` ``[R]``,
        ``prev_slot`` ``[1]``, ``start_odd``, the closing groups' ``cos_win`` / ``sin_win`` / ``entry`` /
        ``dense_entry``), writing their index keys, comp_kv and (when ``dense``) dense_kv rows.

        ``batch``: a B=4 batch step instead, row ``j`` one token of its own session (slot ``s_j``) at position
        ``p_j``, rows independent. The rings, windows and ``dense_kv`` hold several sessions' slots. ``ring_slots``
        ``[R]`` is ``s_j * window + p_j % window``; ``lengths`` is flash_mqa_decode's independent-rows layout
        ``[1, 1, 1, 4 * R]`` (``[n_j .., p_j .., s_j * window .., s_j * index_topk (dense) or 0 ..]``), so row ``j``
        attends its own ring, its own new kv row and its own selected (or dense) rows. A kv source pools every row
        with compress_pool_decode's independent rows: ``win_slot`` / ``prev_slot`` ``[R]`` (its window rows of
        ``p_j`` and ``p_j - 1``), ``entry`` ``[R]`` (-1 where the row closes no group), ``dense_entry`` ``[R]``
        (written whatever ``dense`` is: another row's length decides the variant), ``page_rows`` ``[R]`` (each
        row's page-table row) and the closing groups' ``cos_win`` / ``sin_win`` (row ``j`` at its group's start).
        A scoring select runs :meth:`DeepSeekV41Indexer.select_kv_batch` with ``select_pos`` / ``select_page_rows``
        (``R`` INT32 ``[1]`` each), or its row split with ``select_pos_rows`` / ``select_page_rows_tensor`` (INT32
        ``[R]``).
        """
        rows = tokens.memory_config().shard_spec.shape[0]
        pipes = []
        if self.fused_pipes is not None:
            if not self.fused_prefetch_queued:
                self._queue_fused_prefetch()
            self.fused_prefetch_queued = False
            pipes = [*self.fused_pipes["q_a"], *self.fused_pipes["kv"], *self.fused_pipes["q_b"]]
        comp = self.is_kv_source and self.fused_comp_block is not None
        need_select = self.is_index_source and not dense
        q_a = self._q_a_output(rows) if need_select else None
        q = ttnn.experimental.deepseek.attention_qkv_decode(
            tokens,
            self.fused_w_q_a,
            self.kv_proj.weight,
            self.q_b_proj.weight,
            self.fused_q_a_gamma,
            self.fused_kv_gamma,
            cos,
            sin,
            staging,
            ring_slots,
            epsilon=self.eps,
            prefetcher_pipes=pipes,
            w_comp=self.comp_proj.weight if comp else None,
            comp_output=self.fused_comp_block if comp else None,
            memory_config=self.block_q_memory_config(rows),
            commit_rows=commit_rows,
            q_a_output=q_a,
        )
        if self.is_kv_source:
            assert comp, "a block's compressor columns come out of attention_qkv_decode"
            with _region("COMPRESSOR"):
                gathered = self.fused_comp_block
                if self.tp_size > 1:
                    gathered = ttnn.all_gather(
                        self.fused_comp_block,
                        dim=3,
                        cluster_axis=_tp_cluster_axis(self.device),
                        num_links=1,
                        topology=CCL_TOPOLOGY,
                        memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    )
                windows = {}
                if self.compress_ratio > 1:
                    windows = dict(
                        gate=gathered,
                        win_kv=scache.win_kv,
                        win_gate=scache.win_gate,
                        win_slot=win_slot,
                        prev_slot=prev_slot,
                    )
                # A batch step writes every row's dense_kv entry: the variant is the longest row's.
                writes_dense = dense or batch
                outs = ttnn.experimental.deepseek.compress_pool_decode(
                    gathered,
                    self.comp_norm_weight,
                    epsilon=self.eps,
                    do_pool=True,
                    kv_gate_interleave=self._comp_interleave(),
                    cos=cos_win,
                    sin=sin_win,
                    index_wk=self.index_wk.weight,
                    index_norm_weight=self.index_k_norm.weight,
                    idx_key_cache=scache.idx_key_cache,
                    page_table=scache.idx_page_table,
                    entry=entry,
                    page_row=page_rows if batch else page_row,
                    dense_kv=scache.dense_kv if writes_dense else None,
                    dense_entry=dense_entry if writes_dense else None,
                    comp_kv=scache.comp_kv,
                    start_odd=False if batch else start_odd,
                    independent_rows=batch,
                    **windows,
                )
                for t in outs:
                    ttnn.deallocate(t)
                if gathered is not self.fused_comp_block:
                    ttnn.deallocate(gathered)
        if need_select:
            q_l1 = q.memory_config()
            q_dram = ttnn.to_memory_config(q, ttnn.DRAM_MEMORY_CONFIG)
            ttnn.deallocate(q)
            with _region("SELECT"):
                tiled = False
                if batch:
                    tiled = self.indexer.select_kv_batch(
                        tokens,
                        q_a,
                        cos_row,
                        sin_row,
                        scache,
                        select_pos,
                        select_page_rows,
                        candidates=candidates,
                        build_pool=build_pool,
                        split_keys=split_keys,
                        output_row_stride=self.index_topk,
                        deallocate_inputs=True,
                        compress_pos_rows=select_pos_rows,
                        page_rows_tensor=select_page_rows_tensor,
                    )
                else:
                    self.indexer.select_kv(
                        tokens,
                        q_a,
                        cos_row,
                        sin_row,
                        scache,
                        index_pos,
                        candidates=candidates,
                        build_pool=build_pool,
                        page_row=page_row,
                        split_keys=split_keys,
                        output_row_offset=0,
                        output_row_stride=self.index_topk,
                        deallocate_inputs=True,
                    )
                if not tiled:
                    ttnn.tilize(scache.sel_kv_rows, output_tensor=scache.sel_tile_rows)
            q = ttnn.to_memory_config(q_dram, q_l1)
            ttnn.deallocate(q_dram)
        compressed = self.compress_ratio > 0
        attn = ttnn.experimental.deepseek.flash_mqa_decode(
            q,
            scache.kv,
            lengths,
            selected_kv=(scache.dense_kv if dense else scache.sel_tile_rows) if compressed else None,
            selected_row_offset=0,
            ring_rows=self.window,
            selected_rows=self.index_topk if compressed else 0,
            attention_sink=self.sdpa_sinks_tt,
            scale=self.scaling,
            k_chunk_size=_FLASH_MQA_K_CHUNK,
            num_s_blocks=_FLASH_MQA_S_BLOCKS_BLOCK if compressed else _FLASH_MQA_S_BLOCKS,
            memory_config=self.block_out_memory_config(rows),
            compute_kernel_config=_FLASH_MQA_COMPUTE,
            cos=cos,
            sin=neg_sin,
            new_kv=staging,
            num_rows=rows,
            dense_selected=compressed and dense,
            independent_rows=batch,
        )
        ttnn.deallocate(q)
        # The ring held positions <= p - 1 for the attention; now the block's rows go in at their slots.
        # The staging tile's first R rows, un-tiled, then onto one core (paged_update_cache's input). A sharded
        # untilize_with_unpadding output keeps a tile-high shard, which paged_update_cache rejects.
        if commit_rows is not None:
            # attention_qkv_decode wrote the rows ROW_MAJOR on one core too: paged_update_cache's input as it is.
            ttnn.experimental.paged_update_cache(scache.kv, commit_rows, update_idxs_tensor=ring_slots)
        else:
            new_rows = ttnn.to_memory_config(
                ttnn.untilize_with_unpadding(
                    staging, output_tensor_end=[0, 0, rows - 1, self.head_dim - 1], memory_config=ttnn.L1_MEMORY_CONFIG
                ),
                self._commit_rows_config(rows),
            )
            ttnn.experimental.paged_update_cache(scache.kv, new_rows, update_idxs_tensor=ring_slots)
            ttnn.deallocate(new_rows)
        return self._project_out_block(attn)

    def decode_inputs(self, pos: int, cos_half: torch.Tensor, sin_half: torch.Tensor, rows: int = 1) -> dict:
        """Host-built :meth:`decode` keyword arguments for absolute positions ``pos .. pos + rows - 1``.

        ``cos_half`` / ``sin_half`` are this layer's ``[max_seq, Rd / 2]`` RoPE tables. Every per-position
        argument has one entry per row: ``sliding_pos`` / ``win_slot`` / ``index_pos`` / ``sdpa_cur_pos``
        ``[T]``, ``mask`` ``[T, 1, 1, Skv]``, and ``cos_win`` / ``sin_win`` ``[1, 1, n, Rd]`` / ``entry`` ``[n]``
        for the ``n`` groups the rows close. ``cos`` / ``sin`` / ``neg_sin`` are TILE ``[1, 1, 1, Rd]`` for one
        row and ROW_MAJOR ``[1, 1, T, Rd]`` (one row per position) otherwise. One row bounds SDPA with
        ``sdpa_lengths`` ``[1, 2]`` instead of ``sdpa_cur_pos`` / ``mask``. ``rows > 1`` also gives
        ``ring_rows`` (:meth:`_write_causal_rows`) and ``pool_rows``, the rows that close a group. A compressed layer
        is ``dense`` while one row's group has at most ``index_topk`` entries, and an index source gets ``dense_entry``
        (session slot 0) while a closing group's entry is below ``index_topk``.
        """
        device, window, r = self.device, self.window, self.compress_ratio
        multi = rows > 1
        positions = range(pos, pos + rows)

        def to_device(t, layout=ttnn.TILE_LAYOUT):
            return ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=layout, device=device)

        def int32_rows(values):
            return ttnn.from_torch(
                torch.tensor(values, dtype=torch.int32), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device
            )

        # A TILE table carries per-row positions only for TILE input, so ROW_MAJOR rows take a ROW_MAJOR one.
        rope_layout = ttnn.ROW_MAJOR_LAYOUT if multi else ttnn.TILE_LAYOUT
        cos, sin = make_rope_table(cos_half[pos : pos + rows], sin_half[pos : pos + rows])
        kw = dict(
            cos=to_device(cos, rope_layout),
            sin=to_device(sin, rope_layout),
            neg_sin=to_device(-sin, rope_layout),
            sliding_pos=int32_rows([p % window for p in positions]),
        )
        if multi:
            assert rows <= window, f"{rows} rows would overwrite each other's ring slots"
            # Copy j holds rows 0 .. j in their slots.
            kw["ring_rows"] = int32_rows(
                [(pos + i) % window if i <= j else -1 for j in range(rows) for i in range(rows)]
            )
        counts = [(p + 1) // r for p in positions] if r else [0] * rows
        selected = [min(n, self.index_topk) for n in counts]
        if not multi:
            kw["sdpa_lengths"] = int32_rows([[min(pos + 1, window), selected[0]]])
        elif r == 0:
            kw["sdpa_cur_pos"] = int32_rows([min(p, window - 1) for p in positions])
        if r == 0:
            return kw
        if self.is_kv_source:
            closing = tuple(j for j, p in enumerate(positions) if (p + 1) % r == 0)
            if multi:
                kw["pool_rows"] = closing
            else:
                kw["pool"] = bool(closing)
            if r > 1:
                kw["win_slot"] = int32_rows([p % r for p in positions])
            if closing:
                # Group j stands at its first token, j * ratio.
                starts = [positions[j] + 1 - r for j in closing]
                cos_win, sin_win = make_rope_table(cos_half[starts], sin_half[starts])
                kw["cos_win"], kw["sin_win"] = to_device(cos_win), to_device(sin_win)
                kw["entry"] = int32_rows([positions[j] // r for j in closing])
        if DENSE_SELECT and self.is_index_source:
            # Also for an index source receiving its group's rows (``received_entry``) from another stage.
            below = [p // r if p // r < self.index_topk else -1 for p in positions if (p + 1) % r == 0]
            if below and max(below) >= 0:
                kw["dense_entry"] = int32_rows(below)
        # Every compressed layer of a dense group attends dense_kv, which its sources write before it.
        kw["dense"] = DENSE_SELECT and not multi and counts[0] <= self.index_topk
        if self.is_index_source and counts[-1] > 0:
            kw["select"] = True
            # A row with no key yet still selects one; its mask hides the result.
            kw["index_pos"] = int32_rows([_SELECT_KV_RATE * max(n, 1) - 1 for n in counts])
            indexer = self.indexer
            if counts[-1] > indexer.candidate_topk_blocks * indexer.candidate_block_size and (
                indexer.is_candidate_source or indexer.uses_candidates
            ):
                assert not multi, "the two-level select decodes one row at a time"
                kw["candidates"] = True
                kw["build_pool"] = indexer.uses_candidates
        if not multi:
            return kw
        if pos >= window - 1:
            kw["sdpa_cur_pos"] = int32_rows([window + s - 1 for s in selected])
        else:
            mask = torch.full((rows, 1, 1, window + self.index_topk), _MASK_NEG)
            for j, (p, s) in enumerate(zip(positions, selected)):
                mask[j, ..., : min(p + 1, window)] = 0
                mask[j, ..., window : window + s] = 0
            kw["mask"] = to_device(mask)
        return kw


def candidate_buffers(device, config, with_pool: bool, rows: int = 1) -> dict:
    """The candidate source's outputs and, ``with_pool``, a consumer's pool, as
    :class:`DeepSeekV41LayerCache` keyword arguments (all zero, in DRAM).

    ``rows > 1`` builds the multi-row verify-block buffers (``*_rows``, plus ``pool_masks_rows`` /
    ``pool_counts_rows`` for ``build_candidate_pool``'s union pool)."""

    def int32_zeros(shape):
        return ttnn.from_torch(
            torch.zeros(shape, dtype=torch.int32),
            dtype=ttnn.int32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

    suffix = "" if rows == 1 else "_rows"
    buffers = {
        f"cand_blocks{suffix}": int32_zeros((rows, config.candidate_topk_blocks)),
        f"pool_count{suffix}": int32_zeros((rows,)),
    }
    if with_pool:
        pool_size = rows * config.candidate_topk_blocks * config.candidate_block_size
        assert pool_size % CSA_INDEX_BLOCK_SIZE == 0, f"the {pool_size}-key pool must fill whole index blocks"
        pool_blocks = pool_size // CSA_INDEX_BLOCK_SIZE
        buffers.update(
            {
                f"pool_keys{suffix}": _index_key_pool(device, pool_blocks, CSA_INDEX_BLOCK_SIZE, config.index_head_dim),
                f"pool_rows{suffix}": int32_zeros((1, pool_size)),
                f"pool_page_table{suffix}": ttnn.from_torch(
                    torch.arange(pool_blocks, dtype=torch.int32).reshape(1, pool_blocks),
                    dtype=ttnn.int32,
                    layout=ttnn.ROW_MAJOR_LAYOUT,
                    device=device,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                ),
            }
        )
        if rows > 1:
            buffers["pool_masks_rows"] = int32_zeros((1, pool_size))
            buffers["pool_counts_rows"] = int32_zeros((rows,))
    return buffers


def uses_candidate_pool(config, max_seq: int) -> bool:
    """Whether the candidate source's group outgrows the candidate pool within ``max_seq`` tokens."""
    source = config.candidate_source_layer_id
    if source < 0:
        return False
    ratio = config.compress_ratios[source]
    return max_seq // ratio > config.candidate_topk_blocks * config.candidate_block_size


def key_split_layers(
    config,
    layers,
    max_seq: int,
    min_keys: int = KEY_SPLIT_MIN_KEYS,
    candidate_source_min_keys: int = CANDIDATE_SOURCE_KEY_SPLIT_MIN_KEYS,
) -> set[int]:
    """The index sources in ``layers`` that score more than ``min_keys`` keys
    (``candidate_source_min_keys`` for the candidate source) within ``max_seq`` tokens.
    A candidate consumer scores at most the candidate pool.

    With the ``*_CROSSOVER_KEYS`` thresholds and ``max_seq = pos + 1`` these are the layers whose
    select at ``pos`` is faster split."""
    source = config.candidate_source_layer_id
    pool_size = config.candidate_topk_blocks * config.candidate_block_size
    split = set()
    for li in layers:
        if li not in config.index_source_layer_ids:
            continue
        max_keys = max_seq // config.compress_ratios[li]
        if 0 <= source < li:
            max_keys = min(max_keys, pool_size)
        threshold = candidate_source_min_keys if li == source and uses_candidate_pool(config, max_seq) else min_keys
        if max_keys > threshold:
            split.add(li)
    return split


def build_decode_caches(device, config, layers, max_seq: int, verify_rows: int = 1) -> dict:
    """Empty batch-1 decode caches for ``layers``, by layer id.

    Every layer owns its ``kv`` ring. A compressed layer aliases its kv source's window,
    compressed-KV, index-key and selection buffers, so its kv and index sources must be
    in ``layers`` too. Past the candidate pool the candidate source's group also gets
    :func:`candidate_buffers`, so the candidate source must be in ``layers`` with its consumers.
    ``verify_rows > 1`` adds the selection buffers of a :meth:`~DeepSeekV41Attention.decode` step with
    ``S == verify_rows``.
    """
    window, dh = config.sliding_window, config.head_dim
    two_level = uses_candidate_pool(config, max_seq)

    def zeros(shape, layout):
        return ttnn.from_torch(
            torch.zeros(shape), dtype=ttnn.bfloat16, layout=layout, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )

    shared, caches = {}, {}
    for i in sorted(layers):
        r = config.compress_ratios[i]
        if r:
            src = max(s for s in config.kv_source_layer_ids if s <= i)
            index_src = max(s for s in config.index_source_layer_ids if s <= i)
            assert {src, index_src} <= set(layers), f"layer {i} reads layers {src} / {index_src}; decode them too"
            if src not in shared:
                blocks = -(-(max_seq // r) // CSA_INDEX_BLOCK_SIZE)
                shared[src] = dict(
                    win_kv=zeros((1, 1, r, dh), ttnn.TILE_LAYOUT) if r > 1 else None,
                    win_gate=zeros((1, 1, r, dh), ttnn.TILE_LAYOUT) if r > 1 else None,
                    idx_key_cache=_index_key_pool(device, blocks, CSA_INDEX_BLOCK_SIZE, config.index_head_dim),
                    comp_kv=zeros((blocks, 1, CSA_INDEX_BLOCK_SIZE, dh), ttnn.ROW_MAJOR_LAYOUT),
                    idx_page_table=ttnn.from_torch(
                        torch.arange(blocks, dtype=torch.int32).reshape(1, blocks),
                        dtype=ttnn.int32,
                        layout=ttnn.ROW_MAJOR_LAYOUT,
                        device=device,
                        memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    ),
                    sel_kv=zeros((1, 1, window + config.index_topk, dh), ttnn.ROW_MAJOR_LAYOUT),
                    sel_tile=zeros((1, 1, window + config.index_topk, dh), ttnn.TILE_LAYOUT),
                    dense_kv=zeros((1, 1, config.index_topk, dh), ttnn.TILE_LAYOUT),
                )
                if verify_rows > 1:
                    rows = verify_rows * (window + config.index_topk)
                    shared[src].update(
                        sel_kv_rows=zeros((1, 1, rows, dh), ttnn.ROW_MAJOR_LAYOUT),
                        sel_tile_rows=zeros((1, 1, rows, dh), ttnn.TILE_LAYOUT),
                    )
                source = config.candidate_source_layer_id
                if two_level and src == max(s for s in config.kv_source_layer_ids if s <= source):
                    consumers = [li for li in layers if li in config.index_source_layer_ids and li > source]
                    assert source in layers or not consumers, f"candidate consumers {consumers} need layer {source}"
                    shared[src].update(candidate_buffers(device, config, with_pool=bool(consumers)))
                    if verify_rows > 1:
                        shared[src].update(
                            candidate_buffers(device, config, with_pool=bool(consumers), rows=verify_rows)
                        )
        caches[i] = DeepSeekV41LayerCache(kv=zeros((1, 1, window, dh), ttnn.TILE_LAYOUT), **(shared[src] if r else {}))
    return caches
