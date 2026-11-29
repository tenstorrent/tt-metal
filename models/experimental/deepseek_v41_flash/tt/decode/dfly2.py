# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""AngelSpec's DFly2 drafter (``AngelSlim/DS-V4.1-Flash-DFly2-B6``) on the persistent decode stage.

What it computes is ``tests/dfly2_reference.py`` (written from AngelSpec's code); in short, for the block at the anchor
``A`` (the round's bonus token, at position ``A``; ``A - 1`` the last accepted row of the verify block just run):

* Block input ``[x_A, mask x5]``; slot 0 gets the MTP fusion ``gate * eh_proj(enorm(E(x_A)) :: hnorm(h_{A-1}))``,
  ``h_{A-1}`` the target's final-normed hidden at that row (stashed by every verify block, :attr:`target_hidden`).
* Three V4.1 blocks with DSpark's stage layout, so they are :class:`~.dspark.DeepSeekV41DSparkStage` s (mHC, latent
  MQA, block FFN on the persistent MoE server as layers 40-42). Their attention reads target layer ``(28, 32, 36)[i]``'s
  keys in place: its ring (positions ``A - 128 .. A - 1``, the round's rejected rows already restored by the fixup) and
  the global rows its indexer picked for row ``A - 1`` in the verify block (each of those layers keeps its own block
  selections, see ``prepare_spec_decode``), or the group's dense rows while the context fits the select; then the
  block's own 6 latents, bidirectional. RoPE is the compressed layers' (``compress_rope_theta``, YaRN).
* The served chain over slots ``0 .. k``: ``h' = h + SwiGLU(hn :: en) + attentive_read(hn :: en)`` with ``en`` the
  previous slot's token embedding (``x_{A-1}``, ``x_A``, then the drafts), and the slot's proposal ``argmax(head(h'))``.
  The ``hn`` halves of every projection run once over the block; each step adds its ``en`` halves. The head of a step
  scores only the uncorrected logits' top candidates (:data:`DFLY2_TOPK` per TP rank, gathered): the correction moves
  a hidden by a small delta, whose argmax lies among them (see ``tests/dfly2_acceptance.py --topk``).

Greedy only. The FFN requests are 4-row: a 6-row block goes as rows 0-3 and rows 4, 5 (twice).
"""

from __future__ import annotations

import os
from types import SimpleNamespace

import torch
import ttnn

from models.experimental.deepseek_v41_flash.tt.config import DFly2Loader, dequantized, dspark_weights
from models.experimental.deepseek_v41_flash.tt.decode.dspark import (
    BLOCK_ROWS,
    DSPARK_SERVER_LAYER_BASE,
    DeepSeekV41DSparkStage,
    _as_float,
    _lookup_rows,
    _packet_fields,
    _rms,
    _rows,
    _softmax_rows,
    _upload_packet,
)
from models.experimental.deepseek_v41_flash.tt.decode.dspark import _decode_activation, _rope_tail  # noqa: F401
from models.experimental.deepseek_v4_flash.tt.common import _HIFI4, _MASK_NEG, CCL_TOPOLOGY, DeepSeekV4Module
from models.experimental.deepseek_v4_flash.tt.decode.attention import (
    _interleaved_rotate_matrix,
    _tp_cluster_axis,
    make_rope_table,
)
from models.experimental.deepseek_v4_flash.tt.decode.moe import _tp_all_reduce
from models.experimental.deepseek_v4_flash.tt.embedding import DeepSeekV4Embedding  # noqa: F401
from models.experimental.deepseek_v4_flash.tt.layers import LinearDecode
from models.experimental.deepseek_v4_flash.tt.prefill.decoder_layer import load_norm_gamma
from models.experimental.deepseek_v4_flash.tt.weight_cache import _as_cache, _load_weight, _materialize

# The draft block's rows: [x_A, mask x (DFLY2_BLOCK - 1)]. The checkpoint is trained on 6 (B6); a block of at most 4
# rows (enough for 3 drafts) drops the trailing masks and runs on DSpark's (4, 32) tiles with single 4-row FFN requests.
DFLY2_BLOCK = int(os.environ.get("DEEPSEEK_V41_DFLY2_BLOCK", "4"))
DFLY2_ROWS = 4 if DFLY2_BLOCK <= 4 else BLOCK_ROWS
DFLY2_TARGET_LAYERS = (28, 32, 36)
DFLY2_MASK_TOKEN = 128799
MAX_BLOCK_SLOTS = 16
# Candidates per TP rank the corrected head scores (0: the full vocabulary every step, the reference's head).
DFLY2_TOPK = int(os.environ.get("DEEPSEEK_V41_DFLY2_TOPK", "0"))
# The stages' attention on flash_mqa_decode's bidirectional block mode (0: generic matmul / softmax ops).
DFLY2_FLASH = os.environ.get("DEEPSEEK_V41_DFLY2_FLASH", "1") == "1"
_FLASH_COMPUTE = ttnn.WormholeComputeKernelConfig(
    math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=False, fp32_dest_acc_en=False, packer_l1_acc=False
)
# The chain's token-dependent projections as per-token tables (one row lookup a step) instead of matmuls.
DFLY2_EN_TABLE = os.environ.get("DEEPSEEK_V41_DFLY2_EN_TABLE", "1") == "1"
# The chain's per-step head on a DRAM-sharded matmul_decode copy of lm_head (0: the decode lm_head's matmul).
DFLY2_HEAD_DECODE = os.environ.get("DEEPSEEK_V41_DFLY2_HEAD_DECODE", "0") == "1"
# The served chain as this many parallel (Jacobi) sweeps over slots 0 .. k, each slot taking the previous sweep's drafts
# as its tokens (the first sweep: the mask token), instead of k sequential steps. Slots 1 .. passes are exact; the rest
# are proposals conditioned on a sweep-old token. 0: sequential.
DFLY2_JACOBI = int(os.environ.get("DEEPSEEK_V41_DFLY2_JACOBI", "2"))
# The stages' grouped o_a as one block-diagonal matmul_decode straight on the un-tiled rows (no permutes); fits in L1
# beside the decode model with 4-row blocks, but lowers acceptance on device (2.16 -> 2.07 tokens/round, chat): off.
DFLY2_WO_A_BD = os.environ.get("DEEPSEEK_V41_DFLY2_WO_A_BD", "0") == "1"
# Row m's global keys copied by one fill_cache from a device-side row offset (0: an embedding gather of its 512 rows from
# a ROW_MAJOR copy of the whole block selection).
DFLY2_FILL_GATHER = os.environ.get("DEEPSEEK_V41_DFLY2_FILL_GATHER", "1") == "1"
# The chain's projections and the MTP fusion on one-row matmul_decode layers (experimental: the target's verify capture
# then clashes in L1; 0, the default, keeps generic matmuls on DRAM weights).
# Row norms of the input stage by sharded_rmsnorm (the target's) instead of the eltwise + single-core reduce chain.
DFLY2_SHARDED_NORM = os.environ.get("DEEPSEEK_V41_DFLY2_SHARDED_NORM", "1") == "1"
# The correction sweep's attention as one joint-key softmax pass (context, sink and block keys in one matrix; both
# softmax sums from one matmul; the gate folded into the read weights) and RoPE as full-width tables.
DFLY2_CORR_FUSED = os.environ.get("DEEPSEEK_V41_DFLY2_CORR_FUSED", "1") == "1"
# The chain's per-row argmax as the target's verify sampler: gathered candidates + one ttnn.sampling (k = 1).
DFLY2_LEAN_ARGMAX = os.environ.get("DEEPSEEK_V41_DFLY2_LEAN_ARGMAX", "1") == "1"
# The draft's packet ints (ids, rows, offsets), the chain's RoPE rows and its context mask from one
# decode_step_context instead of packet slices, typecasts, RoPE row lookups and the eltwise mask ops.
DFLY2_LEAN_INPUTS = os.environ.get("DEEPSEEK_V41_DFLY2_LEAN_INPUTS", "1") == "1"
# eh_proj's matmul_decode B cores (N blocks; 0 = LinearDecode's default, 20 cores for N = 1280).
DFLY2_EH_BLOCKS = int(os.environ.get("DEEPSEEK_V41_DFLY2_EH_BLOCKS", "40"))
DFLY2_DECODE_MM = os.environ.get("DEEPSEEK_V41_DFLY2_DECODE_MM", "0") == "1"
# The stages' projections stream their DRAM weight slabs through L1 pages of at most this many bytes.
DFLY2_DRAM_STREAM_BYTES = int(os.environ.get("DEEPSEEK_V41_DFLY2_DRAM_STREAM_BYTES", str(48 * 1024)))
# The chain's projections' dtype.
DFLY2_DTYPE = {"bf16": ttnn.bfloat16, "bf8": ttnn.bfloat8_b}[os.environ.get("DEEPSEEK_V41_DFLY2_DTYPE", "bf8")]


_L1_PROBE = os.environ.get("DEEPSEEK_V41_DFLY2_L1_REPORT") == "1"
_l1_last = None


def _l1_probe(device, tag: str) -> None:
    """Debug (DEEPSEEK_V41_DFLY2_L1_REPORT=1, eager): log the L1 buffers below 440 KB that appeared since the last probe."""
    global _l1_last
    if not _L1_PROBE:
        return
    from loguru import logger

    now = {
        (b.address, b.max_size_per_bank)
        for b in ttnn._ttnn.reports.get_buffers(device)
        if "L1" in str(b.buffer_type) and b.address < 440000
    }
    if _l1_last is not None and now != _l1_last:
        logger.info(f"dfly2 L1 probe {tag}: +{sorted(now - _l1_last)} -{sorted(_l1_last - now)}")
    _l1_last = now


def _to_dram(x: ttnn.Tensor) -> ttnn.Tensor:
    """``x`` in DRAM (an L1 ``x`` is freed)."""
    if x.memory_config().buffer_type != ttnn.BufferType.L1:
        return x
    y = ttnn.to_memory_config(x, ttnn.DRAM_MEMORY_CONFIG)
    ttnn.deallocate(x)
    return y


class HeadArgmax:
    """The argmax over the vocabulary of a TP rank's ``[1, 1, 1, V / tp]`` head shard: each rank's best (value, id) from
    one ``decode_sample_candidates`` (its sorted top tile; a TILE-layout ``ttnn.max`` over 1010 tiles runs on one core,
    ~160 us), one 2-row all-gather, then the best rank's id. Exact ties go to the lowest id (lower rank first).
    Returns uint32 ROW_MAJOR ``[1, 1]``."""

    def __init__(self, device, vocab_local: int):
        self.device = device
        tp = device.get_num_devices()
        self.tp = tp
        shard0 = ttnn.ShardTensorToMesh(device, dim=0)
        replicate = ttnn.ReplicateTensorToMesh(device)
        self.inv_temp = ttnn.from_torch(
            torch.ones(1, 1, 1, 1), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, mesh_mapper=replicate
        )
        self.index_offset = ttnn.from_torch(
            (torch.arange(tp, dtype=torch.int32) * vocab_local).reshape(tp, 1, 1, 1),
            dtype=ttnn.int32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=device,
            mesh_mapper=shard0,
        )
        # -rank * 2^-16 on each rank's value: of exactly tied maxima the lowest rank (lowest id) wins.
        self.lead = ttnn.from_torch(
            -torch.arange(tp).float().reshape(tp, 1, 1, 1) * 2.0**-16,
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            mesh_mapper=shard0,
        )
        self.gather = dict(
            dim=3,
            cluster_axis=_tp_cluster_axis(device),
            num_links=1,
            topology=CCL_TOPOLOGY,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

    def __call__(self, local: ttnn.Tensor) -> ttnn.Tensor:
        """``local`` [1, 1, R, V / tp] -> uint32 ROW_MAJOR [1, 1] (R = 1) or [1, 1, R, 1] (each row's token)."""
        r = local.shape[-2]
        vals, idx = ttnn.experimental.deepseek.decode_sample_candidates(
            local, self.inv_temp, self.index_offset, k=32, fill_value=_MASK_NEG, num_workers=64 if r == 1 else 128
        )  # sorted: column 0 is the row's max on this rank and its (offset) id
        v = ttnn.add(ttnn.typecast(ttnn.slice(vals, [0, 0, 0, 0], [1, 1, r, 1]), ttnn.float32), self.lead)
        i = ttnn.typecast(ttnn.to_layout(ttnn.slice(idx, [0, 0, 0, 0], [1, 1, r, 1]), ttnn.TILE_LAYOUT), ttnn.float32)
        both = ttnn.all_gather(ttnn.concat([v, i], dim=2), **self.gather)  # [1, 1, 2R, tp]: values, then ids
        values = ttnn.slice(both, [0, 0, 0, 0], [1, 1, r, self.tp])
        ids = ttnn.slice(both, [0, 0, r, 0], [1, 1, 2 * r, self.tp])
        onehot = ttnn.eq(values, ttnn.max(values, dim=-1, keepdim=True))
        tid = ttnn.sum(ttnn.multiply(onehot, ids), dim=-1, keepdim=True)
        tid = ttnn.to_layout(ttnn.typecast(tid, ttnn.uint32), ttnn.ROW_MAJOR_LAYOUT)
        return ttnn.reshape(tid, [1, 1]) if r == 1 else tid

    def rows_lean(self, local: ttnn.Tensor) -> ttnn.Tensor:
        """``local`` [1, 1, R, V / tp] -> each row's token, uint32 ROW_MAJOR ``[1, 1, 1, R]``, as the target's verify
        sampler picks it: the ranks' sorted candidates all-gathered, then one greedy ``ttnn.sampling`` (k = 1). Exact
        ties between ranks go to either (a draft needs no tie order)."""
        r = local.shape[-2]
        if not hasattr(self, "_k"):
            rep = ttnn.ReplicateTensorToMesh(self.device)
            self._k = ttnn.from_torch(
                torch.ones(r, dtype=torch.int32), dtype=ttnn.int32, device=self.device, mesh_mapper=rep
            )
            self._p = ttnn.from_torch(torch.ones(r), dtype=ttnn.bfloat16, device=self.device, mesh_mapper=rep)
        vals, idx = ttnn.experimental.deepseek.decode_sample_candidates(
            local, self.inv_temp, self.index_offset, k=32, fill_value=_MASK_NEG, num_workers=128
        )
        if self.tp > 1:
            vals = ttnn.all_gather(vals, **self.gather)
            idx = ttnn.all_gather(idx, **self.gather)
        return ttnn.sampling(vals, idx, k=self._k, p=self._p, temp=self._p)


class DFly2Stage(DeepSeekV41DSparkStage):
    """A DFly2 layer: DSpark's stage, its attention keys the target layer's ``[ring | global rows]`` and its block's
    own latents (``ctx_rows = window + index_topk`` context keys, then a tile holding the block and the sink)."""

    def __init__(self, config, stage, weights, device, rot, ring, global_keys, cache, tp):
        super().__init__(
            config,
            stage,
            weights,
            SimpleNamespace(tp_size=tp),
            device,
            rot,
            ring_rows=config.sliding_window,
            cache=cache,
            block_rows=DFLY2_ROWS,
            shares_row=True,
        )
        sink = weights["attn.attn_sink"]().float()
        # 8-row blocks double the activation replicas the projections stage in L1 beside the decode model's buffers:
        # stream their DRAM slabs in smaller K-blocks than the 4-row DSpark drafter does.
        from models.experimental.deepseek_v4_flash.tt.layers import LinearDecode

        for layer in vars(self).values():
            if isinstance(layer, LinearDecode):
                layer.set_dram_stream(DFLY2_DRAM_STREAM_BYTES)
        self.target_ring = ring
        self.global_keys = global_keys
        # flash_mqa_decode's sinks: sink / scale in column 0 of a [local heads, 32] tile per rank.
        scale = config.head_dim**-0.5
        flash_sink = torch.nn.functional.pad(sink.reshape(tp * self.local_heads, 1) / scale, (0, ttnn.TILE_SIZE - 1))
        self.flash_sinks = ttnn.from_torch(
            flash_sink,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            mesh_mapper=ttnn.ShardTensorToMesh(device, dim=0) if tp > 1 else None,
        )
        self.lengths = None  # the drafter's block lengths, shared by the stages (set by DeepSeekV41DFly2)
        # The rank's two o_a groups as one block-diagonal [lh * Dh, groups * o_lora] matmul_decode (batched o_a's
        # buffers do not fit beside the decode model; this one streams its DRAM slab).
        o_lora, lg, per = (
            config.o_lora_rank,
            self.local_groups,
            config.num_attention_heads * config.head_dim // config.o_groups,
        )
        wo_a = weights["attn.wo_a.weight"]

        def block_diag():
            w = wo_a().float()  # [groups * o_lora, per]
            out = torch.zeros(lg * o_lora, tp * lg * per)
            for r in range(tp):
                for gl in range(lg):
                    g = r * lg + gl
                    out[gl * o_lora : (gl + 1) * o_lora, r * lg * per + gl * per : r * lg * per + (gl + 1) * per] = w[
                        g * o_lora : (g + 1) * o_lora
                    ]
            return out

        self.wo_a_bd = LinearDecode(
            block_diag,
            device,
            cache.file(f"attn.wo_a.blockdiag.tp{tp}.decode"),
            dtype=ttnn.bfloat8_b,
            mesh_mapper=ttnn.ShardTensorToMesh(device, dim=-2) if tp > 1 else None,
            K=lg * per,
            N=lg * o_lora,
            rectangle_b_grid=True,
            use_rm_hs=True,
            dram_sharded_weight=True,
        )
        self.wo_a_bd.set_dram_stream(DFLY2_DRAM_STREAM_BYTES)
        self.wo_a_bd.set_output_core_grid(ttnn.CoreRangeSet({self.wo_b.b_core_grid().bounding_box()}))
        self.untile_gain = ttnn.from_torch(
            torch.full((1, 1, DFLY2_ROWS, self.local_heads * config.head_dim), float(2**20)),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            tile=ttnn.Tile((DFLY2_ROWS, ttnn.TILE_SIZE)),
            device=device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(device) if tp > 1 else None,
        )
        # flash_mqa_decode's (8, 32) output block, width-sharded over 8 cores (one core would hold 128 KB of it).
        from models.experimental.deepseek_v4_flash.tt.common import width_sharded_l1_config

        self.o_wide_config = width_sharded_l1_config(
            DFLY2_ROWS, self.local_heads * config.head_dim, device, num_cores=8, tile_height=DFLY2_ROWS
        )
        self.ctx_rows = ring.shape[-2] + global_keys.shape[-2]
        self.kv_rows = self.ctx_rows + ttnn.TILE_SIZE
        bias = torch.zeros(tp, 1, self.block * self.local_heads, self.kv_rows)
        heads = sink.reshape(tp, 1, self.local_heads).repeat(1, self.block, 1)
        bias[:, 0, :, self.ctx_rows + self.block] = heads.reshape(tp, -1)
        self.sink_bias = ttnn.from_torch(
            bias,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            mesh_mapper=ttnn.ShardTensorToMesh(device, dim=0) if tp > 1 else None,
        )

    def attention_block(self, replica, t, q_cos, q_sin, q_neg_sin, kv_cos, kv_sin, bias_row, ring_base=None):
        if not DFLY2_FLASH:
            return self._attention_block_generic(replica, t, q_cos, q_sin, q_neg_sin, kv_cos, kv_sin, bias_row)
        rows, lh, hd = self.block_rows, self.local_heads, self.head_dim
        q_a = self._rows_normed(self.wq_a(replica), self.q_norm_blk, t)
        kv = self._rows_normed(self.wkv(replica), self.kv_norm_blk, t)
        # The replica (80 KB a core) is done with: flash_mqa_decode's buffers need that L1.
        ttnn.deallocate(replica)
        _l1_probe(self.device, "after q/kv projections")
        q = _rows(self.wq_b(_decode_activation(self.wq_b, q_a)))
        q = ttnn.reshape(q, [1, 1, t * lh, hd])
        q = _rope_tail(q, q_cos, q_sin, self.rot)
        if getattr(self, "stop", None) == "a.q":
            return q
        # flash_mqa_decode's block: head-major rows h * R + j over the 8-row block (rows past t are padding queries).
        q = ttnn.pad(ttnn.reshape(q, [1, t, lh, hd]), [(0, 0), (0, rows - t), (0, 0), (0, 0)], 0.0)
        q = ttnn.to_layout(ttnn.reshape(ttnn.permute(q, (0, 2, 1, 3)), [1, 1, lh * rows, hd]), ttnn.ROW_MAJOR_LAYOUT)
        kv = _rope_tail(ttnn.to_layout(kv, ttnn.TILE_LAYOUT), kv_cos, kv_sin, self.rot)
        kv = ttnn.pad(kv, [(0, 0), (0, 0), (0, ttnn.TILE_SIZE - t), (0, 0)], 0.0)
        cos = ttnn.pad(kv_cos, [(0, 0), (0, 0), (0, rows - t), (0, 0)], 0.0)
        neg_sin = ttnn.pad(ttnn.neg(kv_sin), [(0, 0), (0, 0), (0, rows - t), (0, 0)], 0.0)
        if getattr(self, "stop", None) == "a.kv":
            return kv
        if getattr(self, "stop", None) == "a.prep":
            return q
        o = ttnn.experimental.deepseek.flash_mqa_decode(
            q,
            self.target_ring,
            self.lengths,
            selected_kv=self.global_keys,
            selected_row_offset=0,
            ring_rows=self.target_ring.shape[-2],
            selected_rows=self.global_keys.shape[-2],
            attention_sink=self.flash_sinks,
            scale=self.scale,
            k_chunk_size=64,
            num_s_blocks=12,
            memory_config=self.o_wide_config,
            compute_kernel_config=_FLASH_COMPUTE,
            cos=cos,
            sin=neg_sin,
            new_kv=kv,
            num_rows=rows,
            dense_selected=True,
            bidirectional_rows=True,
        )  # (8, 32) block [1, 1, 8, lh * hd] on core (0, 0), inverse RoPE applied
        _l1_probe(self.device, "after flash")
        # Un-tile the (8, 32) block: an RMSNorm whose epsilon (2^40) swamps the rows' mean square, times 2^20, is the
        # identity to ~1e-8 (the target's taps do the same), and sharded_rmsnorm writes ROW_MAJOR rows. Then the
        # grouped o_a, o_b and the DRAM all-reduce of the shared-row path: the block all-reduce's L1 scratch would
        # outlive the draft below the decode model's buffers.
        o = ttnn.experimental.deepseek.sharded_rmsnorm(
            o,
            self.untile_gain,
            epsilon=float(2**40),
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            output_layout=ttnn.ROW_MAJOR_LAYOUT,
        )
        _l1_probe(self.device, "after untile")
        if getattr(self, "stop", None) == "a.flash":
            return o
        if DFLY2_WO_A_BD:
            y = self.wo_a_bd(_decode_activation(self.wo_a_bd, o))  # replicated onto wo_b's B cores
            ttnn.deallocate(o)
            if getattr(self, "stop", None) == "a.wo_a":
                return y
            ob = self.wo_b(y)
            ttnn.deallocate(y)
        else:
            o = ttnn.reshape(o, [1, rows, self.local_groups, -1])
            o = ttnn.matmul(
                ttnn.permute(ttnn.to_layout(o, ttnn.TILE_LAYOUT), (0, 2, 1, 3)), self.wo_a, compute_kernel_config=_HIFI4
            )
            o = ttnn.reshape(ttnn.permute(o, (0, 2, 1, 3)), [1, 1, rows, -1])
            if getattr(self, "stop", None) == "a.wo_a":
                return o
            ob = self.wo_b(_decode_activation(self.wo_b, o))
        if getattr(self, "stop", None) == "a.wo_b":
            return ob
        out = self._all_reduce(ob, layout=ttnn.ROW_MAJOR_LAYOUT)
        _l1_probe(self.device, "after all-reduce")
        if getattr(self, "stop", None) == "a.ar":
            return out
        return self.to_block(out)

    def _attention_block_generic(self, replica, t, q_cos, q_sin, q_neg_sin, kv_cos, kv_sin, bias_row):
        q_a = self._rows_normed(self.wq_a(replica), self.q_norm_blk, t)
        kv = self._rows_normed(self.wkv(replica), self.kv_norm_blk, t)
        q = _rows(self.wq_b(_decode_activation(self.wq_b, q_a)))
        q = ttnn.reshape(q, [1, 1, t * self.local_heads, self.head_dim])
        q = _rope_tail(q, q_cos, q_sin, self.rot)
        kv = _rope_tail(ttnn.to_layout(kv, ttnn.TILE_LAYOUT), kv_cos, kv_sin, self.rot)
        kv = ttnn.pad(kv, [(0, 0), (0, 0), (0, ttnn.TILE_SIZE - t), (0, 0)], 0.0)
        keys = ttnn.concat([self.target_ring, self.global_keys, kv], dim=2)
        scores = ttnn.matmul(q, keys, transpose_b=True, dtype=ttnn.float32, compute_kernel_config=_HIFI4)
        scores = ttnn.add(ttnn.multiply(scores, self.scale), ttnn.add(self.sink_bias, bias_row))
        probs = ttnn.typecast(_softmax_rows(scores), ttnn.bfloat16)
        o = ttnn.matmul(probs, keys, compute_kernel_config=_HIFI4)
        o = _rope_tail(o, q_cos, q_neg_sin, self.rot)
        o = ttnn.reshape(o, [1, t, self.local_groups, -1])
        o = ttnn.matmul(ttnn.permute(o, (0, 2, 1, 3)), self.wo_a, compute_kernel_config=_HIFI4)
        o = ttnn.reshape(ttnn.permute(o, (0, 2, 1, 3)), [1, 1, t, -1])
        # Pad to the block's rows here, at o_b's input width, rather than the hidden-wide output (L1 on the stage).
        o = ttnn.pad(o, [(0, 0), (0, 0), (0, self.block_rows - t), (0, 0)], 0.0)
        out = self._all_reduce(self.wo_b(_decode_activation(self.wo_b, o)), layout=ttnn.ROW_MAJOR_LAYOUT)
        return self.to_block(out)

    def to_block(self, x, memory_config=ttnn.DRAM_MEMORY_CONFIG):
        """ROW_MAJOR ``[1, 1, block_rows, W]`` (already padded) -> the ``(rows, 32)`` block, tilized over many cores (each
        stages a few tiles: one core would stage the whole hidden-wide tile row)."""
        if x.shape[2] < self.block_rows:
            x = ttnn.pad(x, [(0, 0), (0, 0), (0, self.block_rows - x.shape[2]), (0, 0)], 0.0)
        return ttnn.tilize(
            x, tile=ttnn.Tile((self.block_rows, ttnn.TILE_SIZE)), memory_config=memory_config, use_multicore=True
        )

    def forward_block(self, streams, pre_mix, mix, rope: dict, bias_row, t: int, ring_base=None, out_rows=None):
        streams_in = streams
        outs = self.attn_hc_blk(
            streams,
            pre_mix=pre_mix,
            mix=mix,
            norm=(self.attn_norm_blk, self.eps, True),
            replica_grid=self.attn_in_grid,
        )
        if mix is None:
            post, comb, collapsed, attn_pre, replica = outs
        else:
            post, comb, collapsed, attn_pre, streams, replica = outs
            if streams is not streams_in:
                ttnn.deallocate(streams_in)  # superseded (the caller's reference is replaced by what this returns)
            # The previous layer's mix is folded in: free its L1 before this layer's attention needs it.
            for x in mix:
                if x.is_allocated() and x.memory_config().buffer_type == ttnn.BufferType.L1:
                    ttnn.deallocate(x)
        ttnn.deallocate(collapsed)
        _l1_probe(self.device, "after attn hc")
        # The HC's small outputs wait out the attention in DRAM (L1-interleaved, each would hold a slot on every core).
        post, comb, attn_pre = (_to_dram(x) for x in (post, comb, attn_pre))
        if getattr(self, "stop", None) == "attn_hc":
            return replica, None, None
        self._tap("attn_in", replica, t)
        if os.environ.get("DEEPSEEK_V41_DFLY2_L1_REPORT") and not getattr(self, "_l1_reported", False):
            self._l1_reported = True
            from loguru import logger

            bufs = sorted(
                (b.address, b.max_size_per_bank)
                for b in ttnn._ttnn.reports.get_buffers(self.device)
                if "L1" in str(b.buffer_type) and b.address < 400000
            )
            named = {
                n: x.buffer_address()
                for n, x in (
                    ("streams", streams),
                    ("post", post),
                    ("comb", comb),
                    ("attn_pre", attn_pre),
                    ("replica", replica),
                    ("pre_mix", pre_mix),
                )
                if x is not None and x.is_allocated()
            }
            import gc

            low = {a for a, _ in bufs}
            owners = []
            for o in gc.get_objects():
                if isinstance(o, ttnn.Tensor):
                    try:
                        if (
                            o.is_allocated()
                            and o.storage_type() == ttnn.StorageType.DEVICE
                            and o.buffer_address() in low
                        ):
                            owners.append(
                                (
                                    o.buffer_address(),
                                    tuple(o.shape),
                                    str(o.memory_config().memory_layout),
                                    str(o.layout),
                                    str(o.dtype),
                                )
                            )
                    except Exception:
                        pass
            logger.info(
                f"dfly2 L1 below 400000 before stage {id(self) % 1000} attention: {bufs[:40]}; mine {named}; "
                f"owners {owners}"
            )
        attn_out = self.attention_block(replica, t, *rope["q"], *rope["kv"], bias_row)
        if getattr(self, "stop", None) in ("attn", "a.q", "a.kv", "a.prep", "a.flash", "a.wo_a", "a.wo_b", "a.ar"):
            return attn_out, None, None
        self._tap("attn_out", attn_out, t)
        if replica.is_allocated():
            ttnn.deallocate(replica)
        streams_mid = streams
        post2, comb2, row, ffn_pre, streams = self.ffn_hc_blk(
            streams, pre_mix=attn_pre, mix=(post, comb, attn_out), norm=(self.ffn_norm_blk, self.eps)
        )
        if streams is not streams_mid:
            ttnn.deallocate(streams_mid)
        _l1_probe(self.device, "after ffn hc")
        for x in (post, comb, attn_out, attn_pre):
            ttnn.deallocate(x)
        if getattr(self, "stop", None) == "ffn_hc":
            return row, None, None
        self._tap("moe_in", row, 1)
        out = self._split_request(row, single=getattr(self, "rows_needed", 6) <= 4)
        ttnn.deallocate(row)
        _l1_probe(self.device, "after moe")
        self._tap("moe_out", out, 1)
        return streams, ffn_pre, (post2, comb2, out)

    def _split_request(self, row: ttnn.Tensor, single: bool = False) -> ttnn.Tensor:
        """The 8-row block's request page (``(8 x 32)`` tiles, flat) as two 4-row requests -- rows 0-3, then rows 4, 5
        twice (the same experts again, no wider union) -- and their answers back in the 8-row page, rows 6, 7 zero."""
        rows, d = self.block_rows, row.shape[-1] // self.block_rows
        if rows == 4:  # the server's own request page
            ttnn.copy(ttnn.reshape(row, [1, 1, 1, 4 * d]), self.request_rows[0])
            out = self.moe_server.request(self.moe_requester, self.server_layer, self.request_rows[0])
            return ttnn.reshape(out, [1, 1, 1, 4 * d])
        # A face of the 8-row page is 8 rows x 16 values: its first 64 are rows 0-3, the next 32 rows 4-5.
        chunk = rows * 16
        n = rows * d // chunk
        faces = ttnn.reshape(row, [1, 1, n, chunk])
        first = ttnn.slice(faces, [0, 0, 0, 0], [1, 1, n, 64])
        tail = ttnn.slice(faces, [0, 0, 0, 64], [1, 1, n, 96])
        second = ttnn.concat([tail, tail], dim=3)
        answers = []
        parts = (
            ((first, self.request_rows[0]),)
            if single
            else ((first, self.request_rows[0]), (second, self.request_rows[1]))
        )
        for part, dst in parts:
            ttnn.copy(ttnn.reshape(part, [1, 1, 1, 4 * d]), dst)
            out = self.moe_server.request(self.moe_requester, self.server_layer, dst)
            answers.append(ttnn.reshape(out, [1, 1, n, 64]))
        if single:
            # Only rows 0-3 are read after this layer (the last, for a chain of at most 3 drafts): rows 4-7 zero.
            return ttnn.reshape(ttnn.concat([answers[0], ttnn.multiply(answers[0], 0.0)], dim=3), [1, 1, 1, rows * d])
        kept = ttnn.slice(answers[1], [0, 0, 0, 0], [1, 1, n, 32])
        merged = ttnn.concat([answers[0], kept, ttnn.multiply(kept, 0.0)], dim=3)
        return ttnn.reshape(merged, [1, 1, 1, rows * d])


# The three layers as the target's own verify-block decoder layer runs (DFly2Layer): attention_qkv_decode,
# flash_mqa_decode, the gathered batched o_a / o_b and one all-reduce, the FFN mix on the persistent server, weights on
# the stage's prefetcher rings. 0: DFly2Stage (DSpark's stage layout).
DFLY2_TARGET_PATH = os.environ.get("DEEPSEEK_V41_DFLY2_TARGET_PATH", "1") == "1"
# The correction sweeps' output projection the target's way (gathered batched o_a, o_b and down on matmul_decode,
# width-sharded all-reduces); default: with DFLY2_TARGET_PATH.
DFLY2_TARGET_CORR = os.environ.get("DEEPSEEK_V41_DFLY2_TARGET_CORR", "1" if DFLY2_TARGET_PATH else "0") == "1"
# The target layer whose attention shape a DFly2 layer borrows (a sliding layer: no compressor, no indexer).
_DFLY2_ATTN_LAYER = 0
# flash_mqa_decode's key chunk in DFly2Layer (its circular buffers scale with it).
_DFLY2_K_CHUNK = int(os.environ.get("DEEPSEEK_V41_DFLY2_K_CHUNK", "64"))


def _dtype_tag(dtype) -> str:
    """A cache-name suffix for prefetched weights not in the default bfloat8_b ("" for bfloat8_b)."""
    return "" if dtype == ttnn.bfloat8_b else "." + str(dtype).split(".")[-1].lower()


def _target_out_projections(config, wo_a, wo_b, down, device, cache, tp, prefetch_buffers, weight_dtype=ttnn.bfloat8_b):
    """The correction's o_a / o_b as :class:`DeepSeekV41Attention` builds its own (o_a a batched matmul_decode over the
    rank's groups, multicasting onto o_b's B cores; both on the prefetcher rings), plus ``down`` (``[D, I]``, I split
    over the ranks) as a matmul_decode cut like o_b, so their partial outputs add before one all-reduce."""
    from models.experimental.deepseek_v41_flash.tt.decode.attention import DECODE_LAYOUTS
    from models.experimental.deepseek_v41_flash.tt.decode.decode_prefetch import prefetch_rings
    from models.experimental.deepseek_v4_flash.tt.decode.decode_prefetch import check_decode_layout, ring_prefetch
    from models.experimental.deepseek_v4_flash.tt.layers import BatchedLinearDecode

    rings = prefetch_rings(tp) if prefetch_buffers is not None else {}
    row = ttnn.ShardTensorToMesh(device, dim=-2) if tp > 1 else None
    ob = DECODE_LAYOUTS["o_b_proj"]
    o_b = LinearDecode(
        wo_b,
        device,
        cache.file(f"corr.o_b.tp{tp}.row.rect"),
        dtype=weight_dtype,
        mesh_mapper=row,
        **{**ob, "K": ob["K"] // tp},
        **ring_prefetch(rings, "o_b_proj", prefetch_buffers, device, weight_dtype),
        rectangle_b_grid=True,
        use_rm_hs=True,
        dram_sharded_weight=True,
    )
    inter = config.hidden_size // tp  # the correction's intermediate is D wide
    c_down = LinearDecode(
        down,
        device,
        cache.file(f"corr.down.tp{tp}.row.rect"),
        dtype=ttnn.bfloat8_b,
        mesh_mapper=row,
        K=inter,
        N=ob["N"],
        rectangle_b_grid=True,
        use_rm_hs=True,
        dram_sharded_weight=True,
    )
    c_down.set_dram_stream(DFLY2_DRAM_STREAM_BYTES)
    groups, o_lora = config.o_groups, config.o_lora_rank
    in_per_group = config.num_attention_heads * config.head_dim // groups
    lay = check_decode_layout("o_a_proj", in_per_group, o_lora, batch=groups)
    b_blocks, n_blocks = lay["b_blocks"] // tp, lay["n_blocks"] * tp
    o_a = BatchedLinearDecode(
        wo_a,
        device,
        cache.file(f"corr.o_a.tp{tp}.b{b_blocks}n{n_blocks}"),
        dtype=weight_dtype,
        batch=groups // tp,
        global_batch=groups,
        K=in_per_group,
        N=o_lora,
        b_blocks=b_blocks,
        n_blocks=n_blocks,
        mesh_mapper=ttnn.ShardTensorToMesh(device, dim=3) if tp > 1 else None,
        preprocess=lambda w: w.reshape(groups, o_lora, in_per_group).transpose(1, 2).contiguous(),
        **ring_prefetch(rings, "o_a_proj", prefetch_buffers, device, weight_dtype),
        dram_sharded_weight=True,
    )
    o_a.set_output_core_grid(ttnn.CoreRangeSet({o_b.b_core_grid().bounding_box()}))
    return o_a, o_b, c_down


class DFly2Layer:
    """A DFly2 layer the way :meth:`DeepSeekV41DecoderLayer.decode_block` runs a target layer's verify block: ATTN_HC
    (the normed rows' replica on attention_qkv_decode's grid), attention_qkv_decode (q / kv projections, norms and
    RoPE; the new kv rows into a staging tile, no ring written), flash_mqa_decode over target layer ``(28, 32, 36)[i]``'s
    ring and global keys plus the block's own rows (bidirectional), the gathered batched o_a, o_b and one
    width-sharded all-reduce, FFN_HC, and the MoE request that also runs the FFN mix (the server's fused HC post).
    The attention is a :class:`DeepSeekV41Attention` built from this layer's weights (the target's layouts, its
    weights on ``prefetch_buffers``' rings). Same surface as :class:`DFly2Stage` where the drafter reads one."""

    def __init__(
        self,
        config,
        stage,
        weights,
        device,
        ring,
        global_keys,
        cache,
        tp,
        rows,
        prefetch_buffers,
        moe_server,
        moe_requester,
        server_layer,
        weight_dtype=ttnn.bfloat8_b,
    ):
        from models.experimental.deepseek_v41_flash.tt.decode.attention import DeepSeekV41Attention
        from models.experimental.deepseek_v41_flash.tt.decode.decoder_layer import _gain_block
        from models.experimental.deepseek_v4_flash.tt.decode.hyperconnection import DeepSeekV4HyperConnection

        self.device, self.tp, self.block_rows = device, tp, rows
        self.eps = config.rms_norm_eps
        self.target_ring, self.global_keys = ring, global_keys
        self.ctx_rows = ring.shape[-2] + global_keys.shape[-2]
        self.kv_rows = self.ctx_rows + ttnn.TILE_SIZE
        self.moe_server, self.moe_requester, self.server_layer = moe_server, moe_requester, server_layer
        self.rows_needed = rows
        self.lengths = None
        self.stop = None

        def hc(name, prefix):
            return DeepSeekV4HyperConnection(
                config,
                {k: weights[f"hc_{prefix}_{k}"] for k in ("fn", "base", "scale")},
                device,
                cache=cache.sub(name),
                row_major_streams=True,
                bias_in_l1=False,
                fused_fn=True,
            )

        self.attn_hc_blk = hc("hc_attn", "attn")
        self.ffn_hc_blk = hc("hc_ffn", "ffn")
        self.attn_norm_blk = _gain_block(
            load_norm_gamma(weights["attn_norm.weight"], device, cache.file("attn_norm")), rows, device
        )
        self.ffn_norm_blk = _gain_block(
            load_norm_gamma(weights["ffn_norm.weight"], device, cache.file("ffn_norm")), rows, device
        )
        names = {
            "q_a_proj.weight": "attn.wq_a.weight",
            "q_a_norm.weight": "attn.q_norm.weight",
            "q_b_proj.weight": "attn.wq_b.weight",
            "kv_proj.weight": "attn.wkv.weight",
            "kv_norm.weight": "attn.kv_norm.weight",
            "o_a_proj.weight": "attn.wo_a.weight",
            "o_b_proj.weight": "attn.wo_b.weight",
            "sinks": "attn.attn_sink",
        }
        self.attn = DeepSeekV41Attention(
            config,
            _DFLY2_ATTN_LAYER,
            {k: weights[v] for k, v in names.items()},
            device,
            cache=cache.sub("attn.target" + _dtype_tag(weight_dtype)),
            weight_dtype=weight_dtype,
            tp_size=tp,
            use_prefetcher=prefetch_buffers is not None,
            prefetch_buffers=prefetch_buffers,
        )
        if not self.attn.fused_qkv:
            raise RuntimeError("DFly2Layer needs attention_qkv_decode's grid")
        self.attn.enable_block(rows)
        self.replica_grid = self.attn.token_replica_grid(select=False, dense=True)
        self.streams_config = moe_server.streams_memory_config(device, config.hc_mult, rows=rows)
        replicate = ttnn.ReplicateTensorToMesh(device) if tp > 1 else None
        # attention_qkv_decode writes the block's kv rows here (32x32 tile, rows past the block zero for the keys'
        # padding); cache_pos is not read in block mode.
        self.staging = ttnn.from_torch(
            torch.zeros(1, 1, ttnn.TILE_SIZE, config.head_dim),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=replicate,
        )
        # flash_mqa_decode's (rows, 32) block output width-sharded over 8 cores (8 KB each), which o_a's
        # all_gather_for_matmul gathers: the target's one-core block output (64 KB on core (0, 0)) does not fit above
        # flash's circular buffers beside the decode model.
        from models.experimental.deepseek_v4_flash.tt.common import width_sharded_l1_config

        self.o_config = width_sharded_l1_config(
            rows, self.attn.local_num_heads * config.head_dim, device, num_cores=8, tile_height=rows
        )
        self.cache_pos = ttnn.from_torch(
            torch.zeros(1, dtype=torch.int32),
            dtype=ttnn.int32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=device,
            mesh_mapper=replicate,
        )

    def prefetch_weights(self) -> None:
        """Queue o_a's and o_b's ring requests (attention_qkv_decode's slabs are queued right before it)."""
        self.attn.prefetch_weights(one_row=False, fused_qkv=False)

    def _rows_normed(self, x, gain, n):
        rows = ttnn.experimental.deepseek.sharded_rmsnorm(
            x, gain, epsilon=self.eps, memory_config=ttnn.DRAM_MEMORY_CONFIG, output_layout=ttnn.ROW_MAJOR_LAYOUT
        )
        if n < rows.shape[2]:
            rows = ttnn.slice(rows, [0, 0, 0, 0], [1, 1, n, rows.shape[-1]])
        return rows

    def attention_block(self, tokens, cos, sin, neg_sin, cos32, sin32, neg_sin32):
        attn, rows = self.attn, self.block_rows
        pipes = []
        if attn.fused_pipes is not None:
            attn._queue_fused_prefetch()
            attn.fused_prefetch_queued = False
            pipes = [*attn.fused_pipes["q_a"], *attn.fused_pipes["kv"], *attn.fused_pipes["q_b"]]
        q = ttnn.experimental.deepseek.attention_qkv_decode(
            tokens,
            attn.fused_w_q_a,
            attn.kv_proj.weight,
            attn.q_b_proj.weight,
            attn.fused_q_a_gamma,
            attn.fused_kv_gamma,
            cos,
            sin,
            self.staging,
            self.cache_pos,
            epsilon=attn.eps,
            prefetcher_pipes=pipes,
            # q in DRAM (head-major ROW_MAJOR rows): beside the decode model, L1 cannot hold the replica, q in the
            # target's two-core layout and flash_mqa_decode's buffers at once.
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        # The replica (40 KB a core) is done with: free its L1 for flash_mqa_decode.
        ttnn.deallocate(tokens)
        if self.stop == "a.q":
            return q
        if self.stop == "a.kv":
            ttnn.deallocate(q)
            return self.staging
        o = ttnn.experimental.deepseek.flash_mqa_decode(
            q,
            self.target_ring,
            self.lengths,
            selected_kv=self.global_keys,
            selected_row_offset=0,
            ring_rows=self.target_ring.shape[-2],
            selected_rows=self.global_keys.shape[-2],
            attention_sink=attn.sdpa_sinks_tt,
            scale=attn.scaling,
            k_chunk_size=_DFLY2_K_CHUNK,
            num_s_blocks=12,
            memory_config=self.o_config,
            compute_kernel_config=_FLASH_COMPUTE,
            cos=cos32,
            sin=neg_sin32,
            new_kv=self.staging,
            num_rows=rows,
            dense_selected=True,
            bidirectional_rows=True,
        )
        ttnn.deallocate(q)
        if self.stop == "a.flash":
            return o
        # Then o_a's and o_b's: q_b's slab rides the shared ring ahead of o_a's (each ring pops in queue order). Queued
        # per layer, not a layer ahead, so a profiling stop anywhere leaves no request unconsumed.
        self.prefetch_weights()
        return attn._project_out_block(o)

    def forward_block(self, streams, pre_mix, mix, rope: dict, bias_row, t: int, ring_base=None, out_rows=None):
        """``(streams, pre_mix)`` -> ``(streams, ffn_pre, None)``: the server's answer is the mixed streams."""
        assert mix is None, "DFly2Layer's streams come back mixed from the server"
        post, comb, collapsed, attn_pre, tokens = self.attn_hc_blk(
            streams, pre_mix=pre_mix, norm=(self.attn_norm_blk, self.eps, True), replica_grid=self.replica_grid
        )
        ttnn.deallocate(collapsed)
        if self.stop == "attn_hc":
            return tokens, None, None
        attn_out = self.attention_block(tokens, *rope["blk"])
        if tokens.is_allocated():
            ttnn.deallocate(tokens)
        if self.stop in ("a.q", "a.kv", "a.flash", "attn"):
            return attn_out, None, None
        post2, comb2, row, ffn_pre, mixed = self.ffn_hc_blk(
            streams, pre_mix=attn_pre, mix=(post, comb, attn_out), norm=(self.ffn_norm_blk, self.eps)
        )
        for x in (post, comb, attn_out, attn_pre, streams):
            ttnn.deallocate(x)
        if self.stop == "ffn_hc":
            return row, None, None
        out = self.moe_server.request(self.moe_requester, self.server_layer, row, streams=mixed, post=post2, comb=comb2)
        for x in (row, mixed, post2, comb2):
            ttnn.deallocate(x)
        return out, ffn_pre, None


class DeepSeekV41DFly2(DeepSeekV4Module):
    """The DFly2 drafter beside the persistent stage of ``model`` (a ``DeepSeekV41Model`` built with ``verify_rows``
    and ``drafter_on_stage``), with the duck-typed surface the model's DSpark paths use (``server_only``, ``block``,
    ``set_block``, ``draft(greedy=True)``, ``out``)."""

    server_only = True
    block_mode = True
    link = None
    stash = []
    targets = []
    # What the model's DSpark paths size by (no rings or stash of its own are fed).
    ring_rows = 128
    stash_rows = 256
    main_rows = 8
    reads_target_rings = True

    def ring_row(self, slot: int, pos: int) -> int:
        return pos % self.ring_rows

    def __init__(
        self,
        model,
        device,
        lm_head,
        rope_compress,
        cache=None,
        tp_size: int = 4,
        greedy_drafts=None,
        moe_server=None,
        moe_requester: int = 0,
        prefetch_buffers=None,
        **_unused,
    ):
        cache = _as_cache(cache).sub("dfly2")
        config = SimpleNamespace(**{**vars(model.config), "dspark_block_size": DFLY2_BLOCK})
        loader = DFly2Loader()
        self.config, self.device, self.lm_head, self.tp = config, device, lm_head, tp_size
        self.block = DFLY2_BLOCK - 1  # proposals
        self.greedy_drafts = self.block if greedy_drafts is None else int(greedy_drafts)
        if self.greedy_drafts > self.block:
            raise ValueError(f"{self.greedy_drafts} drafts need DEEPSEEK_V41_DFLY2_BLOCK >= {self.greedy_drafts + 1}")
        self.temperature = 0.0
        self.hidden, self.hc, self.window = config.hidden_size, config.hc_mult, config.sliding_window
        self.eps = config.rms_norm_eps
        self.head_dim, self.rope_dim = config.head_dim, config.qk_rope_head_dim
        self.local_heads = config.num_attention_heads // tp_size
        self.local_groups = config.o_groups // tp_size
        self.topk = config.index_topk
        self.moe_server = moe_server
        replicate = ttnn.ReplicateTensorToMesh(device) if tp_size > 1 else None
        shard0 = ttnn.ShardTensorToMesh(device, dim=0) if tp_size > 1 else None
        self._replicate = replicate
        self.rot = ttnn.from_torch(
            _interleaved_rotate_matrix(self.rope_dim), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device
        )
        sm = model.submeshes_io[0]
        self.target_caches = [sm["scaches"][li] for li in DFLY2_TARGET_LAYERS]

        def dram(shape, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT):
            host = torch.zeros(shape, dtype=torch.int32 if dtype in (ttnn.int32, ttnn.uint32) else torch.float32)
            return ttnn.from_torch(
                host,
                dtype=dtype,
                layout=layout,
                device=device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=replicate,
            )

        # Row m's global keys of each target layer (copied out of its block selections, or the dense rows).
        self.global_keys = [dram((1, 1, self.topk, self.head_dim)) for _ in DFLY2_TARGET_LAYERS]
        # The verify block's final-normed rows (the HEAD copies them in), and the row the MTP fusion reads.
        self.target_hidden = dram((1, 1, model.verify_rows, self.hidden), layout=ttnn.ROW_MAJOR_LAYOUT)

        model_rings = prefetch_buffers is None and getattr(model, "use_prefetcher", False)
        if model_rings:
            # The stage's rings (the model keeps (device, buffers) per device): the drafter's layers stream through them.
            entry = getattr(model, "_prefetch_buffers_by_device", {}).get(id(device))
            prefetch_buffers = entry[1] if isinstance(entry, tuple) else entry
        self.prefetch_buffers = prefetch_buffers
        # The layers' projections stream through the stage's rings, which the model sized for its own weight dtype
        # (bfloat4_b on the decode model): the drafter's prefetched weights take that dtype there.
        self.weight_dtype = (
            model.weight_dtype if model_rings and getattr(model, "weight_dtype", None) else ttnn.bfloat8_b
        )
        self.stages = []
        for s in range(3):
            if DFLY2_TARGET_PATH:
                self.stages.append(
                    DFly2Layer(
                        config,
                        s,
                        dspark_weights(loader, s),
                        device,
                        self.target_caches[s].kv,
                        self.global_keys[s],
                        cache.sub(f"mtp.{s}"),
                        tp_size,
                        DFLY2_ROWS,
                        prefetch_buffers,
                        moe_server,
                        moe_requester,
                        DSPARK_SERVER_LAYER_BASE + s,
                        weight_dtype=self.weight_dtype,
                    )
                )
                continue
            st = DFly2Stage(
                config,
                s,
                dspark_weights(loader, s),
                device,
                self.rot,
                self.target_caches[s].kv,
                self.global_keys[s],
                cache.sub(f"mtp.{s}"),
                tp_size,
            )
            st.moe_server, st.moe_requester, st.server_layer = moe_server, moe_requester, DSPARK_SERVER_LAYER_BASE + s
            st.request_rows = [moe_server.request_input(moe_requester, rows=4) for _ in range(2)]
            self.stages.append(st)
        # The last layer's FFN feeds only the chain's slots 0 .. greedy_drafts.
        self.stages[-1].rows_needed = self.greedy_drafts + 1
        self.block_rows = DFLY2_ROWS
        self.kv_rows = self.stages[0].kv_rows
        self.ctx_rows = self.stages[0].ctx_rows

        def w(name):
            return dequantized(loader, name)

        def lin(name, thunk, mapper=replicate, dtype=DFLY2_DTYPE):
            """``thunk`` () -> [K, N] (or [tp, K, N] with a mesh mapper) as a TILE DRAM weight."""
            f = cache.file(name)
            return _load_weight(
                _materialize(thunk, f, dtype), device, cache_file_name=f, dtype=dtype, mesh_mapper=mapper
            )

        def gamma(name, key):
            return load_norm_gamma(w(key), device, cache.file(name))

        d, tp = self.hidden, tp_size
        # MTP fusion: eh_proj [D, 2D] as [2D, D / tp] column shards (all-gathered).
        eh = w("mtp_fusion.eh_proj.weight")
        self.eh_proj = (
            None
            if not (DFLY2_DECODE_MM or DFLY2_TARGET_PATH)
            else LinearDecode(
                eh,
                device,
                cache.file(f"fusion.eh_proj.decode.n{DFLY2_EH_BLOCKS}"),
                dtype=DFLY2_DTYPE,
                mesh_mapper=ttnn.ShardTensorToMesh(device, dim=-1) if tp > 1 else None,
                K=2 * d,
                N=d // tp,
                rectangle_b_grid=True,
                use_rm_hs=True,
                dram_sharded_weight=True,
                n_blocks=DFLY2_EH_BLOCKS or None,
            )
        )
        if self.eh_proj is not None:
            self.eh_proj.set_dram_stream(DFLY2_DRAM_STREAM_BYTES)
        else:
            self.eh_lin = lin(
                "fusion.eh_proj",
                lambda: eh()
                .t()
                .reshape(2 * d, tp, d // tp)
                .permute(1, 0, 2)
                .reshape(tp, 1, 2 * d, d // tp)
                .contiguous(),
                shard0,
            )
        self.enorm = gamma("fusion.enorm", "mtp_fusion.enorm.weight")
        self.hnorm = gamma("fusion.hnorm", "mtp_fusion.hnorm.weight")
        gate = w("mtp_fusion.gate")
        self.fusion_gate = ttnn.from_torch(
            gate().float().reshape(1, 1, 1, d),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            mesh_mapper=replicate,
        )
        self.final_norm_blk = None
        self.final_norm = gamma("final_norm", "final_norm.weight")
        from models.experimental.deepseek_v41_flash.tt.decode.decoder_layer import _gain_block

        self.final_norm_blk = _gain_block(self.final_norm, DFLY2_ROWS, device)
        # The hidden correction. Its input is [hn | en]; every projection splits into its hn and en halves. Per rank:
        # gate / up's local quarter of I (= D), then q_in (1280), kv_in (512) and block_gate (64) whole.
        hc = "hidden_correction."
        acp = hc + "attention."
        gate_w, up_w = w(hc + "gate_proj.weight"), w(hc + "up_proj.weight")
        q_in, kv_in, bgate = w(acp + "q_in.weight"), w(acp + "kv_in.weight"), w(acp + "block_gate.weight")
        self.q_rank, self.kv_dim = 1280, self.head_dim
        inter_local = d // tp

        def halves(half: int):
            cols = slice(half * d, (half + 1) * d)

            def build():
                g, u = gate_w()[:, cols], up_w()[:, cols]  # [I, D]
                rest = torch.cat([q_in()[:, cols], kv_in()[:, cols], bgate()[:, cols]])  # [1280 + 512 + 64, D]
                per = [
                    torch.cat(
                        [g[r * inter_local : (r + 1) * inter_local], u[r * inter_local : (r + 1) * inter_local], rest]
                    ).t()
                    for r in range(tp)
                ]
                return torch.stack(per).unsqueeze(1)  # [tp, 1, D, 2 I / tp + 1856]

            return build

        self.w_hn = lin("corr.hn_cat", halves(0), shard0)
        self.w_en = None if DFLY2_EN_TABLE else lin("corr.en_cat", halves(1), shard0)
        if DFLY2_EN_TABLE:
            # The en halves depend on the previous token alone: per token, W_en (embed_norm * E[t] / rms(E[t])), a row
            # lookup per step instead of a [D, 4416] matmul. [tp, V, 4416] bf16, a rank's slice on each chip.
            en_build = halves(1)
            embed_norm_w = w(hc + "embed_norm.weight")

            def table():
                wt = en_build().float()  # [tp, 1, D, cols]
                e = dequantized(model.loader, "embed.weight")().float()  # [V, D]
                e = e * torch.rsqrt(e.square().mean(-1, keepdim=True) + self.eps) * embed_norm_w().float()
                return torch.stack([e @ wt[r, 0] for r in range(tp)])  # [tp, V, cols]

            f = cache.file("corr.en_table")
            self.en_table = _load_weight(
                _materialize(table, f, ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT),
                device,
                cache_file_name=f,
                dtype=ttnn.bfloat16,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                mesh_mapper=shard0,
            )
        self.split_cols = [inter_local, inter_local, self.q_rank, self.kv_dim, config.num_attention_heads]
        down = w(hc + "down_proj.weight")  # [D, I]
        row_k = ttnn.ShardTensorToMesh(device, dim=-2) if tp > 1 else None
        col_n = ttnn.ShardTensorToMesh(device, dim=-1) if tp > 1 else None

        def dec(name, thunk, mapper, **layout):
            """A one-row matmul_decode layer (``thunk`` the torch [N, K] weight, split over the ranks by ``mapper``)."""
            layer = LinearDecode(
                thunk,
                device,
                cache.file(name + ".decode"),
                dtype=DFLY2_DTYPE,
                mesh_mapper=mapper,
                rectangle_b_grid=True,
                use_rm_hs=True,
                dram_sharded_weight=True,
                **layout,
            )
            layer.set_dram_stream(DFLY2_DRAM_STREAM_BYTES)
            return layer

        # down: [D, I] with I split over the ranks (each rank's partial over its quarter of I).
        if DFLY2_DECODE_MM:
            self.c_down = dec(
                "corr.down", lambda: down(), row_k, K=inter_local, N=d, num_inputA_cores=max(1, inter_local // 64)
            )
        else:
            self.w_down = lin("corr.down", lambda: down().t().reshape(tp, 1, inter_local, d).contiguous(), shard0)
        self.hidden_norm = gamma("corr.hidden_norm", hc + "hidden_norm.weight")
        self.hidden_norm_blk = _gain_block(self.hidden_norm, DFLY2_ROWS, device)
        self.embed_norm = gamma("corr.embed_norm", hc + "embed_norm.weight")
        self.cq_norm = gamma("corr.q_norm", acp + "q_norm.weight")
        self.ckv_norm = gamma("corr.kv_norm", acp + "kv_norm.weight")
        wq_b = w(acp + "wq_b.weight")  # [H * Dh, 1280]
        hd = self.local_heads * self.head_dim
        if DFLY2_DECODE_MM:
            self.c_wq_b = dec("corr.wq_b", lambda: wq_b(), col_n, K=self.q_rank, N=hd, n_blocks=64)
        else:
            self.cwq_b = lin(
                "corr.wq_b",
                lambda: wq_b()
                .t()
                .reshape(self.q_rank, tp, hd)
                .permute(1, 0, 2)
                .reshape(tp, 1, self.q_rank, hd)
                .contiguous(),
                shard0,
            )
        o_lora = config.o_lora_rank
        wo_a = w(acp + "wo_a.weight")
        lg, per = self.local_groups, config.num_attention_heads * self.head_dim // config.o_groups

        def wo_a_block_diag():
            wa = wo_a().float()  # [groups * o_lora, per]
            out = torch.zeros(lg * o_lora, tp * lg * per)
            for r in range(tp):
                for gl in range(lg):
                    g = r * lg + gl
                    out[gl * o_lora : (gl + 1) * o_lora, (r * lg + gl) * per : (r * lg + gl + 1) * per] = wa[
                        g * o_lora : (g + 1) * o_lora
                    ]
            return out

        wo_b = w(acp + "wo_b.weight")  # [D, groups * o_lora]
        if DFLY2_DECODE_MM:
            self.c_wo_a = dec("corr.wo_a.blockdiag", wo_a_block_diag, row_k, K=lg * per, N=lg * o_lora)
            self.c_wo_b = dec("corr.wo_b", lambda: wo_b(), row_k, K=lg * o_lora, N=d)
        else:
            self.cwo_a = lin(
                "corr.wo_a",
                lambda: wo_a()
                .reshape(config.o_groups, o_lora, -1)
                .transpose(1, 2)
                .reshape(tp, lg, -1, o_lora)
                .contiguous(),
                shard0,
            )
            self.cwo_b = lin("corr.wo_b", lambda: wo_b().t().reshape(tp, 1, lg * o_lora, d).contiguous(), shard0)
        if DFLY2_TARGET_CORR:
            from models.experimental.deepseek_v4_flash.tt.common import width_sharded_l1_config

            self.c_o_a, self.c_o_b, self.c_down_d = _target_out_projections(
                config,
                wo_a,
                wo_b,
                down,
                device,
                cache.sub("corr" + _dtype_tag(self.weight_dtype)) if _dtype_tag(self.weight_dtype) else cache,
                tp,
                prefetch_buffers,
                weight_dtype=self.weight_dtype,
            )
            # The read's (rows, 32) block [1, 1, rows, lh * Dh] width-sharded over 8 cores, as o_a's gather takes it.
            self.c_untile_gain = ttnn.from_torch(
                torch.full((1, 1, DFLY2_ROWS, d), float(2**20)),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                tile=ttnn.Tile((DFLY2_ROWS, ttnn.TILE_SIZE)),
                device=device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=replicate,
            )
            self.c_read_config = width_sharded_l1_config(
                DFLY2_ROWS, self.local_heads * self.head_dim, device, num_cores=8, tile_height=DFLY2_ROWS
            )
        heads = config.num_attention_heads
        sink, bsink = w(acp + "attn_sink")().float(), w(acp + "block_sink")().float()
        rel, gbias = w(acp + "block_rel_bias")().float(), w(acp + "block_gate_bias")().float()  # [H, 16]
        lh = self.local_heads

        def sharded(x, dtype=ttnn.bfloat16):
            return ttnn.from_torch(x, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device, mesh_mapper=shard0)

        # The context read's sink at the column after the context keys (its sink tile), per local head.
        ctx_sink = torch.zeros(tp, 1, lh, self.kv_rows)
        ctx_sink[:, 0, :, self.ctx_rows] = sink.reshape(tp, lh)
        self.ctx_sink = sharded(ctx_sink)
        # Slot j's block read: keys 0..j with the relative bias of how far back each is, then the block sink.
        self.block_bias = []
        for j in range(DFLY2_BLOCK):
            b = torch.zeros(tp, 1, lh, j + 2)
            back = j - torch.arange(j + 1)
            b[..., : j + 1] = rel[:, back].reshape(tp, 1, lh, j + 1)
            b[..., j + 1] = bsink.reshape(tp, 1, lh)
            self.block_bias.append(sharded(b, ttnn.float32))
        self.gate_bias = [sharded(gbias[:, j].reshape(tp, 1, 1, lh), ttnn.float32) for j in range(DFLY2_BLOCK)]
        self.scale = self.head_dim**-0.5

        self.embed = model.embed_tokens  # the stage's own token table (its embedding_weight)
        cos_half, sin_half = rope_compress
        self.max_pos = cos_half.shape[0]
        cos, sin = make_rope_table(cos_half, sin_half)
        self.rope_tables = [
            ttnn.from_torch(
                x.reshape(x.shape[-2], x.shape[-1]),
                dtype=ttnn.bfloat16,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=device,
                mesh_mapper=replicate,
            )
            for x in (cos, sin)
        ]
        if DFLY2_TARGET_PATH:
            # decode_step_context's Q28 table of the compressed RoPE family: the layers' (rows, 32) cos / sin / -sin.
            from models.experimental.deepseek_v41_flash.tt.decode.step_context import rope_table

            inv_freq = torch.atan2(sin_half[1].float(), cos_half[1].float()).repeat_interleave(2)
            self.rope_q28 = ttnn.from_torch(
                rope_table(inv_freq, float(cos_half[0, 0].item()), self.max_pos),
                dtype=ttnn.int32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=replicate,
            )
        # The head's rank offset of its V / tp logits columns, for the candidates' ids.
        self.head_tp = getattr(lm_head, "tp_size", 1)
        vocab = config.vocab_size
        self.vocab_local = vocab // self.head_tp
        # The chain's head as a DRAM-sharded matmul_decode (the decode lm_head is a generic matmul): the same bf4
        # weight, the rank's V / tp columns over 101 cores (10 tiles each).
        self.head_dec = None
        if DFLY2_HEAD_DECODE and self.head_tp == tp_size:
            tiles = self.vocab_local // ttnn.TILE_SIZE
            n_blocks = next(b for b in (101, 80, 64, 40, 32) if tiles % b == 0)
            self.head_dec = LinearDecode(
                dequantized(model.loader, "lm_head.weight", translate=True),
                device,
                cache.file("head.decode"),
                dtype=lm_head.linear.weight.dtype,
                mesh_mapper=ttnn.ShardTensorToMesh(device, dim=-1) if tp > 1 else None,
                K=d,
                N=self.vocab_local,
                n_blocks=n_blocks,
                rectangle_b_grid=False,
                use_rm_hs=True,
                dram_sharded_weight=True,
            )
            self.head_dec.set_dram_stream(DFLY2_DRAM_STREAM_BYTES)
        self.rank_offset = ttnn.from_torch(
            (torch.arange(self.head_tp) * self.vocab_local).float().reshape(self.head_tp, 1, 1, 1),
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            mesh_mapper=shard0,
        )
        if DFLY2_TOPK:
            self.rank_offset = ttnn.from_torch(
                (torch.arange(self.head_tp) * self.vocab_local).float().reshape(self.head_tp, 1, 1, 1),
                dtype=ttnn.float32,
                layout=ttnn.TILE_LAYOUT,
                device=device,
                mesh_mapper=shard0,
            )
            # The head's rows as a token table (the candidates' rows are gathered from it).
            head_file = cache.file("head_rows")
            self.head_rows = _load_weight(
                _materialize(dequantized(model.loader, "head.weight"), head_file, ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT),
                device,
                cache_file_name=head_file,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                mesh_mapper=replicate,
            )

        t = DFLY2_BLOCK
        self._fields, offset = {}, 0
        for name, n in {
            "ids": t,
            "pos": t,
            "q_pos": t * lh,
            "prev": 1,
            "frontier_slot": 1,
            "live": 1,
            "n_global": 1,
            "sel_rows": 1 if DFLY2_FILL_GATHER else self.topk,
            "hidden_row": 1,
            "flash_lengths": 4 + DFLY2_ROWS,
        }.items():
            self._fields[name] = (offset, n)
            offset += n
        self.inputs = {"block": dram((1, 1, 1, -(-offset // 32) * 32), ttnn.int32, ttnn.ROW_MAJOR_LAYOUT)}
        cols = torch.arange(self.kv_rows, dtype=torch.float32).reshape(1, 1, 1, -1)
        ring = self.window
        self.bias_consts = {
            name: ttnn.from_torch(v, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device, mesh_mapper=replicate)
            for name, v in {
                "cols": cols,
                "ring_neg": torch.where(cols < ring, _MASK_NEG, 0.0),
                "glob_cols": cols - ring,
                "glob_neg": torch.where((cols >= ring) & (cols < self.ctx_rows), _MASK_NEG, 0.0),
                "block": torch.where(cols < self.ctx_rows + t + 1, 0.0, _MASK_NEG),
                "ctx": torch.where(cols < self.ctx_rows + 1, 0.0, _MASK_NEG),
            }.items()
        }
        one_hot = torch.zeros(1, DFLY2_ROWS, 1, self.hc)
        one_hot[..., 0] = 1
        self.pre_mix_block = ttnn.from_torch(
            one_hot, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, mesh_mapper=replicate
        )
        self.out = {"ids": dram((1, 1, self.block), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)}
        self.dense = True  # the variant set_block staged (which trace drafts it)
        self.debug = None
        if self.head_tp > 1:
            self._argmax = HeadArgmax(device, self.vocab_local)
        if DFLY2_JACOBI:
            self._jacobi_consts(self.greedy_drafts + 1)

    # ------------------------------------------------------------------ host side
    def set_sampling(self, temperature: float) -> None:
        if temperature != 0:
            raise NotImplementedError("the DFly2 drafter drafts greedily")

    def refresh_uniforms(self, seed: int, accept: bool = True) -> None:
        pass

    def write_main(self) -> None:
        pass

    def set_block(self, token: int, frontier: int, prev: int, row: int, dense: bool) -> None:
        """Stage :meth:`draft` for ``token`` at ``frontier + 1``: ``prev`` the token at ``frontier``, ``row`` that
        position's row in the last verify block, ``dense`` its select variant."""
        t, lh = DFLY2_BLOCK, self.local_heads
        A = frontier + 1
        if A + t >= self.max_pos:
            raise ValueError(f"positions up to {A + t} past the {self.max_pos}-row RoPE table")
        positions = list(range(A, A + t))
        values = {
            "ids": [token] + [DFLY2_MASK_TOKEN] * (t - 1),
            "pos": positions,
            "q_pos": [p for p in positions for _ in range(lh)],
            "prev": [prev],
            "frontier_slot": [frontier % self.window],
            "live": [min(self.window, A)],
            "n_global": [min(A, self.topk) if dense else self.topk],
            "sel_rows": [row * self.topk] if DFLY2_FILL_GATHER else [row * self.topk + i for i in range(self.topk)],
            "hidden_row": [row],
            # flash_mqa_decode's block lengths: [p, ring_first_row, selected_first_row, block keys, n_0 .. n_7].
            "flash_lengths": [A, 0, 0, t] + [min(A, self.topk) if dense else self.topk] * DFLY2_ROWS,
        }
        _upload_packet(values, self._fields, self.inputs["block"])
        self.dense = dense

    def profile(self, parts=None, reps=20):
        """Profiling: each prefix of the staged draft captured as a trace and replayed ``reps`` times; returns
        {part: ms}. The server must be in the draft's request mode (the caller's job)."""
        import time

        if parts is None:
            parts = (
                "inputs",
                "layer0.attn_hc",
                "layer0.a.q",
                "layer0.a.prep",
                "layer0.a.flash",
                "layer0.a.wo_a",
                "layer0.a.wo_b",
                "layer0.a.ar",
                "layer0.attn",
                "layer0.ffn_hc",
                "layer0",
                "layer1",
                "layer2",
                "hidden",
            )
            if DFLY2_TARGET_PATH:
                parts = (
                    "inputs",
                    "layer0.attn_hc",
                    "layer0.attn",
                    "layer0.ffn_hc",
                    "layer0",
                    "layer1",
                    "layer2",
                    "hidden",
                )
            if DFLY2_JACOBI:
                parts += tuple(x for i in range(DFLY2_JACOBI) for x in (f"sweep{i}.corr", f"sweep{i}")) + (None,)
            else:
                parts += ("chain0", "en1", "q1", "read1", "pre_ar1", "corr1", "en2", None)
        out = {}
        for part in parts:
            self.draft(greedy=True, stop=part)
            ttnn.synchronize_device(self.device)
            tid = ttnn.begin_trace_capture(self.device, cq_id=0)
            self.draft(greedy=True, stop=part)
            ttnn.end_trace_capture(self.device, tid, cq_id=0)
            ttnn.execute_trace(self.device, tid, cq_id=0, blocking=True)
            t0 = time.perf_counter()
            for _ in range(reps):
                ttnn.execute_trace(self.device, tid, cq_id=0, blocking=False)
            ttnn.synchronize_device(self.device)
            out[part or "full"] = 1000 * (time.perf_counter() - t0) / reps
            ttnn.release_trace(self.device, tid)
        return out

    def debug_draft(self) -> dict:
        """Debug (eager): the staged draft again with every tap kept on host (the stages' too)."""
        self.debug = {}
        for st in self.stages:
            st.debug = {}
        try:
            self.draft(greedy=True)
            out = dict(self.debug)
            out["ids"] = ttnn.to_torch(ttnn.get_device_tensors(self.out["ids"])[0]).flatten()
            return out
        finally:
            self.debug = None
            for st in self.stages:
                st.debug = None

    # ------------------------------------------------------------------ device side (traceable)
    def _tap(self, name, x, n=None):
        if self.debug is not None:
            host = ttnn.to_torch(ttnn.get_device_tensors(x)[0]).float()
            host = host.reshape(-1, host.shape[-1])
            self.debug[name] = host if n is None else host[:n]

    def _gather_context(self, f, dense: bool) -> None:
        """Row ``m``'s global keys of each target layer into :attr:`global_keys` (the dense rows as they are)."""
        if not dense and DFLY2_FILL_GATHER:
            offset = ttnn.reshape(f["sel_rows"], [1])  # row m's first selection row (a multiple of 32)
            for cache, dst in zip(self.target_caches, self.global_keys):
                ttnn.fill_cache(dst, cache.sel_tile_rows, 0, input_row_offset_tensor=offset, num_input_rows=self.topk)
            return
        rows = ttnn.typecast(f["sel_rows"], ttnn.uint32)
        for cache, dst in zip(self.target_caches, self.global_keys):
            src = cache.dense_kv if dense else cache.sel_tile_rows
            if dense:
                ttnn.copy(src, dst)
            else:
                # The selection's 512 rows of row m, gathered by id from the ROW_MAJOR view of the block selections.
                table = ttnn.reshape(ttnn.to_layout(src, ttnn.ROW_MAJOR_LAYOUT), [src.shape[-2], src.shape[-1]])
                picked = ttnn.embedding(rows, table, layout=ttnn.TILE_LAYOUT)
                ttnn.copy(ttnn.reshape(picked, list(dst.shape)), dst)

    def _lean_context(self, dense: bool) -> dict:
        """:data:`DFLY2_LEAN_INPUTS`: everything the draft reads from its packet, from one decode_step_context."""
        from models.experimental.deepseek_v41_flash.tt.decode.step_context import StepContextBuilder, term

        fl = self._fields
        t, rows, r, lh = DFLY2_BLOCK, DFLY2_ROWS, self.greedy_drafts + 1, self.local_heads
        W, ctx_rows = self.window, self.ctx_rows
        sb = StepContextBuilder(self.inputs["block"], {"compress": self.rope_q28})
        off, n = fl["flash_lengths"]
        sb.add_int("lengths", [1, 1, 1, n], [term(src=off + i) for i in range(n)])
        sb.add_int("ids", [1, t], [term(src=fl["ids"][0] + i) for i in range(t)], dtype=ttnn.uint32)
        sb.add_int("pt", [1, 2], [term(src=fl["prev"][0]), term(src=fl["ids"][0])], dtype=ttnn.uint32)
        sb.add_int("h_row", [1, 1], [term(src=fl["hidden_row"][0])], dtype=ttnn.uint32)
        sb.add_int("sel_off", [1], [term(src=fl["sel_rows"][0])])
        sb.add_int("live", [1, 1], [term(src=fl["live"][0])], dtype=ttnn.uint32)
        sb.add_int("ng", [1, 1], [term(src=fl["n_global"][0])], dtype=ttnn.uint32)
        sb.add_rope("blk", "compress", fl["pos"][0], rows=rows, tile_height=rows)
        # flash_mqa_decode's inverse RoPE of the block's rows reads them from 32x32 tiles.
        sb.add_rope("blk32", "compress", fl["pos"][0], rows=rows, tile_height=ttnn.TILE_SIZE)
        sb.add_rope("kv", "compress", fl["pos"][0], rows=r, tile_height=ttnn.TILE_SIZE)
        ctx = sb.run()
        # The chain's context mask: while the ring is filling its frontier slot is live - 1, so its dead ring slots
        # depend on live alone (none once it is full), the dead global rows on n_global alone: two table rows.
        jc = self._jacobi_fused_consts(r)
        n_cols = jc["ring_tab"].shape[-1]
        # ROW_MAJOR rows, summed, then one multi-core tilize (embedding's own TILE output tilizes on one core).
        mask = ttnn.add(
            ttnn.reshape(ttnn.embedding(ctx["live"], jc["ring_tab"], layout=ttnn.ROW_MAJOR_LAYOUT), [1, 1, 1, n_cols]),
            ttnn.reshape(ttnn.embedding(ctx["ng"], jc["glob_tab"], layout=ttnn.ROW_MAJOR_LAYOUT), [1, 1, 1, n_cols]),
        )
        ctx["ctx_bias"] = ttnn.to_layout(mask, ttnn.TILE_LAYOUT)
        return ctx

    def draft(self, greedy: bool = True, dense=None, stop=None):
        """``stop`` (profiling): return after that part -- "inputs", "layer0".."layer2", "hidden", "chainN"."""
        dense = self.dense if dense is None else dense
        t, rows, hc, d, lh = DFLY2_BLOCK, DFLY2_ROWS, self.hc, self.hidden, self.local_heads
        self._lean = DFLY2_LEAN_INPUTS and DFLY2_TARGET_PATH and DFLY2_CORR_FUSED and DFLY2_JACOBI and DFLY2_FILL_GATHER
        if self._lean:
            ctx = self._lean_context(dense)
            f = None
            if not dense:
                for cache, dst in zip(self.target_caches, self.global_keys):
                    ttnn.fill_cache(
                        dst, cache.sel_tile_rows, 0, input_row_offset_tensor=ctx["sel_off"], num_input_rows=self.topk
                    )
            else:
                for cache, dst in zip(self.target_caches, self.global_keys):
                    ttnn.copy(cache.dense_kv, dst)
            for st in self.stages:
                st.lengths = ctx["lengths"]
            rope = {"kv": ctx["kv"], "blk": ctx["blk"] + ctx["blk32"]}
            self._ctx_bias, self._pt = ctx["ctx_bias"], ctx["pt"]
            bias_row = bias_ctx = None
            ids, h_row = ctx["ids"], ctx["h_row"]
        else:
            f = _packet_fields(self.inputs["block"], self._fields)
            ids, pos, q_pos = (ttnn.typecast(f[name], ttnn.uint32) for name in ("ids", "pos", "q_pos"))
            scalar = [1, 1, 1, 1]
            frontier_slot, live, n_global = (_as_float(f[n], scalar) for n in ("frontier_slot", "live", "n_global"))
            self._gather_context(f, dense)
            off, n = self._fields["flash_lengths"]
            blk = None
            if DFLY2_TARGET_PATH:
                from models.experimental.deepseek_v41_flash.tt.decode.step_context import StepContextBuilder, term

                sb = StepContextBuilder(self.inputs["block"], {"compress": self.rope_q28})
                sb.add_int("lengths", [1, 1, 1, n], [term(src=off + i) for i in range(n)])
                sb.add_rope("blk", "compress", self._fields["pos"][0], rows=rows, tile_height=rows)
                # flash_mqa_decode's inverse RoPE of the block's rows reads them from 32x32 tiles.
                sb.add_rope("blk32", "compress", self._fields["pos"][0], rows=rows, tile_height=ttnn.TILE_SIZE)
                ctx = sb.run()
                lengths, blk = ctx["lengths"], ctx["blk"] + ctx["blk32"]
            else:
                lengths = ttnn.slice(self.inputs["block"], [0, 0, 0, off], [1, 1, 1, off + n])
            for st in self.stages:
                st.lengths = lengths
            kv_cos, kv_sin = (_lookup_rows(pos, tb) for tb in self.rope_tables)
            q_cos, q_sin = (_lookup_rows(q_pos, tb) for tb in self.rope_tables)
            rope = {"q": (q_cos, q_sin, ttnn.neg(q_sin)), "kv": (kv_cos, kv_sin), "blk": blk}
            c = self.bias_consts
            back = ttnn.subtract(frontier_slot, c["cols"])
            back = ttnn.add(back, ttnn.multiply(ttnn.ltz(back), float(self.window)))
            ring_dead = ttnn.multiply(c["ring_neg"], ttnn.ge(back, live))
            glob_dead = ttnn.multiply(c["glob_neg"], ttnn.ge(c["glob_cols"], n_global))
            ctx_bias = ttnn.add(ring_dead, glob_dead)
            self._ctx_bias = ctx_bias
            bias_row = ttnn.typecast(ttnn.add(c["block"], ctx_bias), ttnn.bfloat16)
            bias_ctx = ttnn.typecast(ttnn.add(c["ctx"], ctx_bias), ttnn.bfloat16)
            h_row = ttnn.typecast(f["hidden_row"], ttnn.uint32)

        # Block input, slot 0 fused with the target's hidden at row m.
        embedded = ttnn.reshape(
            ttnn.embedding(ids, self.embed.embedding_weight, layout=ttnn.ROW_MAJOR_LAYOUT), [1, 1, t, d]
        )
        x_row = ttnn.slice(embedded, [0, 0, 0, 0], [1, 1, 1, d])
        x0 = ttnn.to_layout(x_row, ttnn.TILE_LAYOUT)
        if DFLY2_SHARDED_NORM:
            # enorm / hnorm as the target norms its rows: sharded_rmsnorm on a width-sharded ROW_MAJOR row.
            h_prev = ttnn.reshape(
                ttnn.embedding(h_row, ttnn.reshape(self.target_hidden, [-1, d]), layout=ttnn.ROW_MAJOR_LAYOUT),
                [1, 1, 1, d],
            )
            fin = ttnn.concat([self._row_norm(x_row, self.enorm), self._row_norm(h_prev, self.hnorm)], dim=-1)
        else:
            h_prev = ttnn.reshape(
                ttnn.embedding(h_row, ttnn.reshape(self.target_hidden, [-1, d]), layout=ttnn.TILE_LAYOUT), [1, 1, 1, d]
            )
            fin = ttnn.concat([_rms(x0, self.enorm, self.eps), _rms(h_prev, self.hnorm, self.eps)], dim=-1)
        if self.eh_proj is not None:
            fused = _rows(self.eh_proj(_decode_activation(self.eh_proj, fin)))
        else:
            fused = ttnn.linear(fin, self.eh_lin, compute_kernel_config=_HIFI4)
        if self.tp > 1:
            fused = ttnn.all_gather(
                fused,
                dim=3,
                cluster_axis=_tp_cluster_axis(self.device),
                num_links=1,
                topology=CCL_TOPOLOGY,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
        x0 = ttnn.add(x0, ttnn.multiply(fused, self.fusion_gate))
        rest = ttnn.slice(embedded, [0, 0, 1, 0], [1, 1, t, d])
        block_in = ttnn.concat([ttnn.to_layout(x0, ttnn.ROW_MAJOR_LAYOUT), rest], dim=2)
        block_in = ttnn.pad(block_in, [(0, 0), (0, 0), (0, rows - t), (0, 0)], 0.0)
        if stop == "inputs":
            return block_in
        self._tap("block_in", block_in, t)
        stacked = ttnn.repeat(block_in, ttnn.Shape([1, 1, hc, 1]))
        first, last = self.stages[0], self.stages[-1]
        streams = ttnn.tilize(stacked, tile=ttnn.Tile((rows, ttnn.TILE_SIZE)), memory_config=first.streams_config)
        ttnn.deallocate(stacked)
        pre_mix, mix = self.pre_mix_block, None
        for i, stage in enumerate(self.stages):
            stage.stop = stop[len("layer0.") :] if stop and stop.startswith(f"layer{i}.") else None
            streams, pre_mix, mix = stage.forward_block(streams, pre_mix, mix, rope, bias_row, t)
            if stage.stop:
                stage.stop = None
                return streams
            if stop == f"layer{i}":
                return streams
            if self.debug is not None:
                self.debug.update({f"layer{i}.{k}": v for k, v in (getattr(stage, "debug", None) or {}).items()})
        collapsed = last.ffn_hc_blk(streams, pre_mix=pre_mix, mix=mix)[2]
        hidden = ttnn.to_layout(last._rows_normed(collapsed, self.final_norm_blk, t), ttnn.TILE_LAYOUT)  # [1,1,6,D]
        self._hn = None
        if DFLY2_SHARDED_NORM:
            # The correction's hidden_norm of the final-normed rows: both norms on the collapsed (rows, 32) block.
            normed = ttnn.experimental.deepseek.sharded_rmsnorm(collapsed, self.final_norm_blk, epsilon=self.eps)
            hn = ttnn.experimental.deepseek.sharded_rmsnorm(
                normed,
                self.hidden_norm_blk,
                epsilon=self.eps,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                output_layout=ttnn.ROW_MAJOR_LAYOUT,
            )
            ttnn.deallocate(normed)
            self._hn = ttnn.to_layout(hn, ttnn.TILE_LAYOUT)
        self._tap("hidden", hidden, t)
        if stop == "hidden":
            return hidden
        if DFLY2_JACOBI:
            return self._chain_jacobi(hidden, f, rope, bias_ctx, DFLY2_JACOBI, stop=stop)
        return self._chain(hidden, f, rope, bias_ctx, stop=stop)

    def _chain(self, hidden, f, rope, bias_ctx, stop=None):
        """The served chain (see the module docstring); writes :attr:`out` ``["ids"]``."""
        d, lh, hd, t = self.hidden, self.local_heads, self.head_dim, DFLY2_BLOCK
        k = self.greedy_drafts
        hn = _rms(hidden, self.hidden_norm, self.eps)
        hn_parts = ttnn.linear(hn, self.w_hn, compute_kernel_config=_HIFI4)  # [1, 1, 6, cols] per rank
        if DFLY2_TOPK:
            base = self.lm_head.linear(ttnn.slice(hidden, [0, 0, 1, 0], [1, 1, k + 1, d]))  # rows = slots 1..k
            _, idx = ttnn.topk(ttnn.typecast(base, ttnn.bfloat16), DFLY2_TOPK, dim=-1)
            cand = ttnn.add(ttnn.typecast(idx, ttnn.float32), self.rank_offset)
            if self.head_tp > 1:
                cand = ttnn.all_gather(
                    cand,
                    dim=3,
                    cluster_axis=_tp_cluster_axis(self.device),
                    num_links=1,
                    topology=CCL_TOPOLOGY,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                )
            cand = ttnn.slice(cand, [0, 0, 0, 0], [1, 1, k, cand.shape[-1]])
            n_cand = cand.shape[-1]
            cand_rows = ttnn.embedding(
                ttnn.typecast(ttnn.reshape(cand, [1, -1]), ttnn.uint32), self.head_rows, layout=ttnn.TILE_LAYOUT
            )
            cand_rows = ttnn.reshape(cand_rows, [1, k, n_cand, d])
        # Layer 36's context keys, then a zero tile whose first row is the sink's.
        zero_tile = ttnn.multiply(ttnn.slice(self.global_keys[-1], [0, 0, 0, 0], [1, 1, ttnn.TILE_SIZE, hd]), 0.0)
        ctx_keys = ttnn.concat([self.stages[-1].target_ring, self.global_keys[-1], zero_tile], dim=2)
        if self._lean:
            prev_token = [self._pt]
        else:
            prev = ttnn.typecast(ttnn.reshape(f["prev"], [1, 1]), ttnn.uint32)
            token = ttnn.typecast(ttnn.slice(f["ids"], [0, 0], [1, 1]), ttnn.uint32)
            prev_token = [prev, token]
        if not self._lean:
            q_cos, q_sin, q_nsin = rope["q"]
            kv_cos, kv_sin = rope["kv"]
        block_keys, ids = [], []
        cols = self.split_cols
        bounds = [0]
        for n in cols:
            bounds.append(bounds[-1] + n)
        for j in range(k + 1):
            tok = prev if j == 0 else (token if j == 1 else ids[-1])
            if self.w_en is None:
                table = ttnn.reshape(self.en_table, [self.en_table.shape[-2], self.en_table.shape[-1]])
                en_parts = ttnn.reshape(
                    ttnn.embedding(ttnn.reshape(tok, [1, 1]), table, layout=ttnn.TILE_LAYOUT),
                    [1, 1, 1, hn_parts.shape[-1]],
                )
            else:
                e = ttnn.reshape(
                    ttnn.embedding(ttnn.reshape(tok, [1, 1]), self.embed.embedding_weight, layout=ttnn.TILE_LAYOUT),
                    [1, 1, 1, d],
                )
                en_parts = ttnn.linear(_rms(e, self.embed_norm, self.eps), self.w_en, compute_kernel_config=_HIFI4)
            parts = ttnn.add(en_parts, ttnn.slice(hn_parts, [0, 0, j, 0], [1, 1, j + 1, hn_parts.shape[-1]]))

            def part(i):
                return ttnn.slice(parts, [0, 0, 0, bounds[i]], [1, 1, 1, bounds[i + 1]])

            rq = slice(j * lh, (j + 1) * lh)
            qc, qs, qn = (
                ttnn.slice(x, [rq.start, 0], [rq.stop, x.shape[-1]])
                if len(x.shape) == 2
                else ttnn.slice(x, [0, 0, rq.start, 0], [1, 1, rq.stop, x.shape[-1]])
                for x in (q_cos, q_sin, q_nsin)
            )
            kc, ks = (
                ttnn.slice(x, [j, 0], [j + 1, x.shape[-1]])
                if len(x.shape) == 2
                else ttnn.slice(x, [0, 0, j, 0], [1, 1, j + 1, x.shape[-1]])
                for x in (kv_cos, kv_sin)
            )
            bk = _rope_tail(_rms(part(3), self.ckv_norm, self.eps), kc, ks, self.rot)  # [1, 1, 1, 512]
            block_keys.append(bk)
            if j == 0:
                if stop == "chain0":
                    return bk
                continue  # slot 0's proposal is no draft; its block key is read by the slots after it
            if stop == f"en{j}":
                return parts
            act = ttnn.multiply(ttnn.silu(part(0)), part(1))
            if DFLY2_DECODE_MM:
                delta = _rows(self.c_down(_decode_activation(self.c_down, act)))  # rank partial [1, 1, 1, D]
            else:
                delta = ttnn.linear(act, self.w_down, compute_kernel_config=_HIFI4)
            ql = _rms(part(2), self.cq_norm, self.eps)
            if DFLY2_DECODE_MM:
                q = ttnn.reshape(_rows(self.c_wq_b(_decode_activation(self.c_wq_b, ql))), [1, 1, lh, hd])
            else:
                q = ttnn.reshape(ttnn.linear(ql, self.cwq_b, compute_kernel_config=_HIFI4), [1, 1, lh, hd])
            q = _rope_tail(q, qc, qs, self.rot)
            if stop == f"q{j}":
                return q
            s = ttnn.matmul(q, ctx_keys, transpose_b=True, dtype=ttnn.float32, compute_kernel_config=_HIFI4)
            s = ttnn.add(ttnn.multiply(s, self.scale), ttnn.add(self.ctx_sink, bias_ctx))
            p = ttnn.typecast(_softmax_rows(s), ttnn.bfloat16)
            read = ttnn.matmul(p, ctx_keys, compute_kernel_config=_HIFI4)  # [1, 1, lh, hd]
            keys = ttnn.concat(block_keys, dim=2)  # [1, 1, j + 1, hd]
            bl = ttnn.matmul(q, keys, transpose_b=True, dtype=ttnn.float32, compute_kernel_config=_HIFI4)
            bl = ttnn.multiply(bl, self.scale)
            bl = ttnn.concat([bl, ttnn.multiply(ttnn.slice(bl, [0, 0, 0, 0], [1, 1, lh, 1]), 0.0)], dim=-1)
            bl = ttnn.add(bl, self.block_bias[j])  # keys' relative bias, then the sink column (its logit = sink)
            bp = _softmax_rows(bl)
            bp = ttnn.typecast(ttnn.slice(bp, [0, 0, 0, 0], [1, 1, lh, j + 1]), ttnn.bfloat16)
            bread = ttnn.matmul(bp, keys, compute_kernel_config=_HIFI4)  # [1, 1, lh, hd]
            g = ttnn.tanh(ttnn.add(ttnn.typecast(self._local_heads(part(4)), ttnn.float32), self.gate_bias[j]))
            g = ttnn.reshape(ttnn.typecast(g, ttnn.bfloat16), [1, 1, lh, 1])
            read = ttnn.add(read, ttnn.multiply(bread, g))
            read = _rope_tail(read, qc, qn, self.rot)
            if stop == f"read{j}":
                return read
            if DFLY2_DECODE_MM:
                o = ttnn.reshape(read, [1, 1, 1, -1])  # heads in order: group g's 8 heads, contiguous
                o = self.c_wo_a(_decode_activation(self.c_wo_a, o))
                corr = ttnn.add(delta, _rows(self.c_wo_b(_decode_activation(self.c_wo_b, o))))
            else:
                o = ttnn.reshape(read, [1, self.local_groups, 1, -1])
                o = ttnn.reshape(ttnn.matmul(o, self.cwo_a, compute_kernel_config=_HIFI4), [1, 1, 1, -1])
                corr = ttnn.add(delta, ttnn.linear(o, self.cwo_b, compute_kernel_config=_HIFI4))
            if stop == f"pre_ar{j}":
                return corr
            if self.tp > 1:
                corr = ttnn.to_layout(
                    _tp_all_reduce(
                        ttnn.to_layout(ttnn.to_memory_config(corr, ttnn.DRAM_MEMORY_CONFIG), ttnn.ROW_MAJOR_LAYOUT),
                        self.device,
                    ),
                    ttnn.TILE_LAYOUT,
                )
            corrected = ttnn.add(ttnn.slice(hidden, [0, 0, j, 0], [1, 1, j + 1, d]), corr)
            if stop == f"corr{j}":
                return corrected
            self._tap(f"slot{j}.corrected", corrected, 1)
            if DFLY2_TOPK:
                rows_j = ttnn.slice(cand_rows, [0, j - 1, 0, 0], [1, j, n_cand, d])
                sc = ttnn.matmul(corrected, rows_j, transpose_b=True, dtype=ttnn.float32, compute_kernel_config=_HIFI4)
                sc = ttnn.reshape(sc, [1, 1, 1, n_cand])
                best = ttnn.argmax(ttnn.to_layout(sc, ttnn.ROW_MAJOR_LAYOUT), dim=-1, keepdim=True)
                onehot = ttnn.eq(
                    ttnn.typecast(ttnn.to_layout(best, ttnn.TILE_LAYOUT), ttnn.float32), self._cand_cols(n_cand)
                )
                cand_j = ttnn.slice(cand, [0, 0, j - 1, 0], [1, 1, j, n_cand])
                tid = ttnn.sum(ttnn.multiply(onehot, cand_j), dim=-1, keepdim=True)
                tid = ttnn.to_layout(ttnn.typecast(tid, ttnn.uint32), ttnn.ROW_MAJOR_LAYOUT)
                ids.append(ttnn.reshape(ttnn.slice(tid, [0, 0, 0, 0], [1, 1, 1, 1]), [1, 1]))
            else:
                ids.append(self._head_argmax(corrected))
        out = ttnn.concat(
            [ttnn.reshape(i, [1, 1, 1]) for i in ids] + [ttnn.reshape(ids[-1], [1, 1, 1])] * (self.block - k), dim=-1
        )
        ttnn.copy(ttnn.to_memory_config(ttnn.typecast(out, ttnn.uint32), ttnn.DRAM_MEMORY_CONFIG), self.out["ids"])
        return self.out["ids"]

    def _jacobi_consts(self, r: int) -> dict:
        """The R-row chain's per-row constants (built once)."""
        cache = self.__dict__.setdefault("_jac", {})
        if r in cache:
            return cache[r]
        tp, lh, h = self.tp, self.local_heads, self.config.num_attention_heads
        acp = "hidden_correction.attention."
        w = lambda key: dequantized(DFly2Loader(), key)
        sink = w(acp + "attn_sink")().float()
        rel, bsink = w(acp + "block_rel_bias")().float(), w(acp + "block_sink")().float()
        gbias = w(acp + "block_gate_bias")().float()  # [H, 16]
        shard0 = ttnn.ShardTensorToMesh(self.device, dim=0) if tp > 1 else None

        def sharded(x, dtype=ttnn.bfloat16):
            return ttnn.from_torch(x, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=self.device, mesh_mapper=shard0)

        ctx_sink = torch.zeros(tp, 1, r * lh, self.kv_rows)
        ctx_sink[:, 0, :, self.ctx_rows] = sink.reshape(tp, 1, lh).repeat(1, r, 1).reshape(tp, r * lh)
        # Row j * lh + h's block logits: keys 0 .. j with their relative bias, keys past j masked, then the sink column.
        bias = torch.full((tp, 1, r * lh, r + 1), _MASK_NEG)
        for j in range(r):
            back = j - torch.arange(j + 1)
            bias[:, 0, j * lh : (j + 1) * lh, : j + 1] = rel[:, back].reshape(tp, lh, j + 1)
            bias[:, 0, j * lh : (j + 1) * lh, r] = bsink.reshape(tp, lh)
        gate_bias = gbias[:, :r].t().reshape(r, tp, lh).permute(1, 0, 2).reshape(tp, 1, r, lh)
        mask_tok = ttnn.from_torch(
            torch.full((1, 1), DFLY2_MASK_TOKEN, dtype=torch.int32),
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=self.device,
            mesh_mapper=self._replicate,
        )
        cache[r] = {
            "ctx_sink": sharded(ctx_sink),
            "block_bias": sharded(bias, ttnn.float32),
            "gate_bias": sharded(gate_bias, ttnn.float32),
            "mask": mask_tok,
        }
        return cache[r]

    def _jacobi_fused_consts(self, r: int) -> dict:
        """:data:`DFLY2_CORR_FUSED`'s constants for ``R = r`` slots (rows ``j * lh + h``), built once.

        The joint keys are ``[ctx keys (ctx_rows) | sink tile | block keys tile]`` (``n = ctx_rows + 64`` rows): the
        sink tile's column 0 is the context sink, column 1 the block sink (zero keys, so they only add to the sums).
        ``ind`` [n, 32] sums a row's context (col 0) and block (col 1) weights in one matmul; its columns 2.. sum the
        context sink column alone (positive, so their reciprocals stay finite; ``gate`` zeroes them)."""
        cache = self.__dict__.setdefault("_jacf", {})
        if r in cache:
            return cache[r]
        tp, lh, h, hd, rd = self.tp, self.local_heads, self.config.num_attention_heads, self.head_dim, self.rope_dim
        acp = "hidden_correction.attention."
        w = lambda key: dequantized(DFly2Loader(), key)
        sink = w(acp + "attn_sink")().float().reshape(tp, lh)
        rel, bsink = w(acp + "block_rel_bias")().float(), w(acp + "block_sink")().float().reshape(tp, lh)
        gbias = w(acp + "block_gate_bias")().float()  # [H, 16]
        ctx, T = self.ctx_rows, ttnn.TILE_SIZE
        n = ctx + 2 * T
        rows = r * lh
        bias = torch.zeros(tp, 1, rows, n)
        bias[..., ctx + 2 :] = _MASK_NEG
        relr = rel.reshape(tp, lh, -1)
        for j in range(r):
            sl = slice(j * lh, (j + 1) * lh)
            bias[:, 0, sl, ctx] = sink
            bias[:, 0, sl, ctx + 1] = bsink
            for i in range(j + 1):
                bias[:, 0, sl, ctx + T + i] = relr[:, :, j - i]
        ind = torch.zeros(n, T)
        ind[: ctx + 1, 0] = 1
        ind[ctx + 1 :, 1] = 1
        ind[ctx, 2:] = 1
        ind_t = torch.zeros(T, n)
        ind_t[0, : ctx + 1] = 1
        ind_t[1, ctx + 1 :] = 1
        rexp = torch.zeros(rows, r)
        for j in range(r):
            rexp[j * lh : (j + 1) * lh, j] = 1
        pick = torch.zeros(tp, 1, rows, h)
        for k in range(tp):
            for j in range(r):
                for hh in range(lh):
                    pick[k, 0, j * lh + hh, k * lh + hh] = 1
        col1 = torch.zeros(h, T)
        col1[:, 1] = 1
        gb = torch.zeros(tp, 1, rows, T)
        gbr = gbias.reshape(tp, lh, -1)
        for j in range(r):
            gb[:, 0, j * lh : (j + 1) * lh, 1] = gbr[:, :, j]
        one0 = torch.zeros(1, 1, rows, T)
        one0[..., 0] = 1
        rot_full = torch.zeros(hd, hd)
        rot_full[hd - rd :, hd - rd :] = _interleaved_rotate_matrix(rd).float().reshape(rd, rd)
        dev, rep = self.device, self._replicate
        shard0 = ttnn.ShardTensorToMesh(dev, dim=0) if tp > 1 else None

        def up(x, dtype=ttnn.bfloat16, mapper=rep):
            return ttnn.from_torch(
                x.reshape(x.shape if x.dim() == 4 and mapper is shard0 else (1, 1) + tuple(x.shape[-2:])),
                dtype=dtype,
                layout=ttnn.TILE_LAYOUT,
                device=dev,
                mesh_mapper=mapper,
            )

        scale = hd**-0.5
        W, topk = self.window, self.topk
        ring_tab = torch.zeros(W + 1, n)
        for live in range(W + 1):
            ring_tab[live, live:W] = _MASK_NEG
        glob_tab = torch.zeros(topk + 1, n)
        for ng in range(topk + 1):
            glob_tab[ng, W + ng : ctx] = _MASK_NEG

        def table(x):
            return ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, mesh_mapper=rep)

        cache[r] = {
            "ring_tab": table(ring_tab),
            "glob_tab": table(glob_tab),
            "rexp_s": up(rexp * scale),
            "bias": up(bias, ttnn.float32, shard0),
            "ind": up(ind, ttnn.float32),
            "ind_t": up(ind_t, ttnn.float32),
            "rexp": up(rexp),
            "pick": up(pick, mapper=shard0),
            "col1": up(col1),
            "gate_bias": up(gb, ttnn.float32, shard0),
            "one0": up(one0, ttnn.float32),
            "rot": up(rot_full),
            "zero_tile": up(torch.zeros(T, hd)),
            "ones": {m: up(torch.ones(m, hd - rd)) for m in (r, rows)},
            "ones_s": up(torch.full((rows, hd - rd), scale)),
            "zeros": {m: up(torch.zeros(m, hd - rd)) for m in (r, rows)},
            "scale": scale,
        }
        return cache[r]

    def _rope_full(self, x, cos_full, sin_full, rot):
        """Interleaved RoPE on the trailing columns of ``x`` from full-width tables (ones / zeros on the nope part)."""
        return ttnn.add(
            ttnn.multiply(x, cos_full), ttnn.multiply(ttnn.matmul(x, rot, compute_kernel_config=_HIFI4), sin_full)
        )

    def _fused_corr_attention(self, jc, q, keys, part4, k_ctx, bias_all, tabs):
        """Gated two-softmax correction read (before the inverse RoPE) in one joint pass; see :meth:`_jacobi_fused_consts`."""
        r = keys.shape[-2]
        cq_s, sq_s, ck, sk = tabs
        keys = self._rope_full(keys, ck, sk, jc["rot"])
        k_all = ttnn.concat([k_ctx, ttnn.pad(keys, [(0, 0), (0, 0), (0, ttnn.TILE_SIZE - r), (0, 0)], 0.0)], dim=2)
        qs = self._rope_full(q, cq_s, sq_s, jc["rot"])  # the softmax scale is in the tables
        t = ttnn.add(
            ttnn.matmul(qs, k_all, transpose_b=True, dtype=ttnn.float32, compute_kernel_config=_HIFI4), bias_all
        )
        e = ttnn.exp(ttnn.subtract(t, ttnn.max(t, dim=-1, keepdim=True)))
        z = ttnn.matmul(e, jc["ind"], dtype=ttnn.float32, compute_kernel_config=_HIFI4)  # [rows, 32]: ctx / block sums
        g = ttnn.matmul(
            ttnn.multiply(ttnn.matmul(jc["rexp"], part4, compute_kernel_config=_HIFI4), jc["pick"]),
            jc["col1"],
            dtype=ttnn.float32,
            compute_kernel_config=_HIFI4,
        )
        gate = ttnn.add(ttnn.tanh(ttnn.add(g, jc["gate_bias"])), jc["one0"])  # [1, tanh(gate), 0 ..]
        coef = ttnn.matmul(
            ttnn.multiply(ttnn.reciprocal(z), gate), jc["ind_t"], dtype=ttnn.float32, compute_kernel_config=_HIFI4
        )
        wts = ttnn.multiply(e, coef, dtype=ttnn.bfloat16)
        return ttnn.matmul(wts, k_all, compute_kernel_config=_HIFI4)  # [1, 1, R lh, hd]

    def _chain_jacobi(self, hidden, f, rope, bias_ctx, passes: int, stop=None):
        """:meth:`_chain` as ``passes`` sweeps over the ``R = k + 1`` slots at once (rows, see :data:`DFLY2_JACOBI`)."""
        d, lh, hd = self.hidden, self.local_heads, self.head_dim
        k = self.greedy_drafts
        r = k + 1
        cst = self._jacobi_consts(r)
        hid = ttnn.slice(hidden, [0, 0, 0, 0], [1, 1, r, d])
        hn = (
            _rms(hid, self.hidden_norm, self.eps)
            if self._hn is None
            else (self._hn if r == self._hn.shape[-2] else ttnn.slice(self._hn, [0, 0, 0, 0], [1, 1, r, d]))
        )
        hn_parts = ttnn.linear(hn, self.w_hn, compute_kernel_config=_HIFI4)
        if not DFLY2_CORR_FUSED:
            zero_tile = ttnn.multiply(ttnn.slice(self.global_keys[-1], [0, 0, 0, 0], [1, 1, ttnn.TILE_SIZE, hd]), 0.0)
            ctx_keys = ttnn.concat([self.stages[-1].target_ring, self.global_keys[-1], zero_tile], dim=2)
            ctx_bias = ttnn.add(cst["ctx_sink"], bias_ctx)
        if self._lean:
            prev_token = [self._pt]
        else:
            prev = ttnn.typecast(ttnn.reshape(f["prev"], [1, 1]), ttnn.uint32)
            token = ttnn.typecast(ttnn.slice(f["ids"], [0, 0], [1, 1]), ttnn.uint32)
            prev_token = [prev, token]
        if not self._lean:
            q_cos, q_sin, q_nsin = rope["q"]
            kv_cos, kv_sin = rope["kv"]

        def rows_of(x, n):
            if x.shape[-2] == n:
                return x
            return (
                ttnn.slice(x, [0, 0], [n, x.shape[-1]])
                if len(x.shape) == 2
                else ttnn.slice(x, [0, 0, 0, 0], [1, 1, n, x.shape[-1]])
            )

        if not self._lean:
            qc, qs, qn = (rows_of(x, r * lh) for x in (q_cos, q_sin, q_nsin))
            kc, ks = (rows_of(x, r) for x in (kv_cos, kv_sin))
        bounds = [0]
        for n in self.split_cols:
            bounds.append(bounds[-1] + n)
        table = ttnn.reshape(self.en_table, [self.en_table.shape[-2], self.en_table.shape[-1]])
        if DFLY2_CORR_FUSED:
            jc = self._jacobi_fused_consts(r)
            rows = r * lh
            ones, zeros = jc["ones"], jc["zeros"]
            if self._lean:
                # Full-width key tables of the R positions; q's rows (slot j's lh heads) by the row expansion matmul,
                # the softmax scale folded into it.
                kc, ks, kn = rope["kv"]
                ck, sk, skn = (ttnn.concat([base[r], x], dim=-1) for base, x in ((ones, kc), (zeros, ks), (zeros, kn)))

                def expand(e, x):
                    return ttnn.matmul(jc[e], x, compute_kernel_config=_HIFI4)

                tabs = (expand("rexp_s", ck), expand("rexp_s", sk), ck, sk)
                inv = (expand("rexp", ck), expand("rexp", skn))
            else:
                tabs = (
                    ttnn.concat([jc["ones_s"], ttnn.multiply(qc, jc["scale"])], dim=-1),
                    ttnn.concat([zeros[rows], ttnn.multiply(qs, jc["scale"])], dim=-1),
                    ttnn.concat([ones[r], kc], dim=-1),
                    ttnn.concat([zeros[r], ks], dim=-1),
                )
                inv = (ttnn.concat([ones[rows], qc], dim=-1), ttnn.concat([zeros[rows], qn], dim=-1))
            k_ctx = ttnn.concat([self.stages[-1].target_ring, self.global_keys[-1], jc["zero_tile"]], dim=2)
            bias_all = (
                ttnn.add(jc["bias"], self._ctx_bias)
                if self._lean
                else ttnn.add(
                    jc["bias"],
                    ttnn.pad(
                        self._ctx_bias,
                        [(0, 0), (0, 0), (0, 0), (0, self.ctx_rows + 2 * ttnn.TILE_SIZE - self._ctx_bias.shape[-1])],
                        0.0,
                    ),
                )
            )
        guesses = [cst["mask"]] * (k - 1)
        tid = None
        for sweep in range(passes):
            toks = ttnn.reshape(ttnn.concat(prev_token + guesses, dim=1), [1, r])
            en_parts = ttnn.reshape(ttnn.embedding(toks, table, layout=ttnn.TILE_LAYOUT), [1, 1, r, hn_parts.shape[-1]])
            parts = ttnn.add(en_parts, hn_parts)

            def part(i):
                return ttnn.slice(parts, [0, 0, 0, bounds[i]], [1, 1, r, bounds[i + 1]])

            act = ttnn.multiply(ttnn.silu(part(0)), part(1))
            ql = self._narrow_rms(part(2), self.cq_norm)
            if DFLY2_CORR_FUSED:
                q = ttnn.reshape(ttnn.linear(ql, self.cwq_b, compute_kernel_config=_HIFI4), [1, 1, r * lh, hd])
                read = self._fused_corr_attention(
                    jc, q, self._narrow_rms(part(3), self.ckv_norm), part(4), k_ctx, bias_all, tabs
                )
                read = self._rope_full(read, inv[0], inv[1], jc["rot"])
                delta = None
            else:
                keys = _rope_tail(self._narrow_rms(part(3), self.ckv_norm), kc, ks, self.rot)  # [1, 1, R, 512]
                if DFLY2_DECODE_MM:
                    delta = _rows(self.c_down(_decode_activation(self.c_down, act)))
                    q = _rows(self.c_wq_b(_decode_activation(self.c_wq_b, ql)))
                else:
                    delta = None if DFLY2_TARGET_CORR else ttnn.linear(act, self.w_down, compute_kernel_config=_HIFI4)
                    q = ttnn.linear(ql, self.cwq_b, compute_kernel_config=_HIFI4)
                q = _rope_tail(ttnn.reshape(q, [1, 1, r * lh, hd]), qc, qs, self.rot)
                s = ttnn.matmul(q, ctx_keys, transpose_b=True, dtype=ttnn.float32, compute_kernel_config=_HIFI4)
                p = ttnn.typecast(_softmax_rows(ttnn.add(ttnn.multiply(s, self.scale), ctx_bias)), ttnn.bfloat16)
                read = ttnn.matmul(p, ctx_keys, compute_kernel_config=_HIFI4)  # [1, 1, R lh, hd]
                bl = ttnn.matmul(q, keys, transpose_b=True, dtype=ttnn.float32, compute_kernel_config=_HIFI4)
                bl = ttnn.concat(
                    [
                        ttnn.multiply(bl, self.scale),
                        ttnn.multiply(ttnn.slice(bl, [0, 0, 0, 0], [1, 1, r * lh, 1]), 0.0),
                    ],
                    dim=-1,
                )
                bp = _softmax_rows(ttnn.add(bl, cst["block_bias"]))
                bp = ttnn.typecast(ttnn.slice(bp, [0, 0, 0, 0], [1, 1, r * lh, r]), ttnn.bfloat16)
                bread = ttnn.matmul(bp, keys, compute_kernel_config=_HIFI4)  # [1, 1, R lh, hd]
                g = ttnn.add(ttnn.typecast(self._local_heads(part(4)), ttnn.float32), cst["gate_bias"])  # [1, 1, R, lh]
                g = ttnn.reshape(ttnn.typecast(ttnn.tanh(g), ttnn.bfloat16), [1, 1, r * lh, 1])
                read = _rope_tail(ttnn.add(read, ttnn.multiply(bread, g)), qc, qn, self.rot)
            if DFLY2_TARGET_CORR:
                # The target's output projection: the read as a (rows, 32) block, gathered into the batched o_a, o_b,
                # plus down's partial, one width-sharded all-reduce.
                for proj in (self.c_o_a, self.c_o_b):
                    if proj.use_prefetcher:
                        proj.fetch_weights()
                blk = ttnn.tilize(
                    ttnn.reshape(ttnn.to_layout(read, ttnn.ROW_MAJOR_LAYOUT), [1, 1, r, lh * hd]),
                    tile=ttnn.Tile((r, ttnn.TILE_SIZE)),
                    memory_config=self.c_read_config,
                )
                gathered = ttnn.experimental.deepseek.all_gather_for_matmul(
                    blk, ttnn.CoreRangeSet({self.c_o_a.b_core_grid().bounding_box()}), num_groups=self.local_groups
                )
                ttnn.deallocate(blk)
                y = self.c_o_a(gathered)
                ttnn.deallocate(gathered)
                y = ttnn.experimental.view(y, [1, 1, y.shape[-2], self.local_groups * self.config.o_lora_rank])
                ob = self.c_o_b(y)
                ttnn.deallocate(y)
                dd = self.c_down_d(_decode_activation(self.c_down_d, ttnn.to_layout(act, ttnn.ROW_MAJOR_LAYOUT)))
                # o_b's (rows, 32) partial and down's ROW_MAJOR one (same shards), each all-reduced, as DRAM tile rows.
                if self.tp > 1:
                    axis = _tp_cluster_axis(self.device)
                    ob = ttnn.experimental.deepseek.width_sharded_all_reduce(
                        ob, cluster_axis=axis, num_links=2, topology=CCL_TOPOLOGY
                    )
                    dd = ttnn.experimental.deepseek.width_sharded_all_reduce(
                        dd, cluster_axis=axis, num_links=2, topology=CCL_TOPOLOGY
                    )
                # Un-tile o_b's (rows, 32) block: sharded_rmsnorm with an epsilon (2^40) that swamps the rows' mean
                # square, times 2^20, is the identity to ~1e-8 and writes ROW_MAJOR rows (as DFly2Stage un-tiles).
                ob = ttnn.experimental.deepseek.sharded_rmsnorm(
                    ob,
                    self.c_untile_gain,
                    epsilon=float(2**40),
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    output_layout=ttnn.ROW_MAJOR_LAYOUT,
                )
                dd = ttnn.to_memory_config(dd, ttnn.DRAM_MEMORY_CONFIG)
                corr = ttnn.add(ttnn.tilize_with_zero_padding(ob), ttnn.tilize_with_zero_padding(dd))
            elif DFLY2_DECODE_MM:
                o = self.c_wo_a(_decode_activation(self.c_wo_a, ttnn.reshape(read, [1, 1, r, -1])))
                corr = ttnn.add(delta, _rows(self.c_wo_b(_decode_activation(self.c_wo_b, o))))
            else:
                o = ttnn.permute(ttnn.reshape(read, [1, r, self.local_groups, -1]), (0, 2, 1, 3))
                o = ttnn.reshape(
                    ttnn.permute(ttnn.matmul(o, self.cwo_a, compute_kernel_config=_HIFI4), (0, 2, 1, 3)), [1, 1, r, -1]
                )
                corr = ttnn.add(delta, ttnn.linear(o, self.cwo_b, compute_kernel_config=_HIFI4))
            if self.tp > 1 and not DFLY2_TARGET_CORR:
                corr = ttnn.to_layout(
                    _tp_all_reduce(
                        ttnn.to_layout(ttnn.to_memory_config(corr, ttnn.DRAM_MEMORY_CONFIG), ttnn.ROW_MAJOR_LAYOUT),
                        self.device,
                    ),
                    ttnn.TILE_LAYOUT,
                )
            corrected = ttnn.add(hid, corr)
            if stop == f"sweep{sweep}.corr":
                return corrected
            if not hasattr(self, "_argmax"):
                self._argmax = HeadArgmax(self.device, self.vocab_local)
            if self.head_dec is not None:
                local = _rows(self.head_dec(_decode_activation(self.head_dec, corrected)))
            else:
                local = self.lm_head.linear(corrected)
            if DFLY2_LEAN_ARGMAX:
                tid = self._argmax.rows_lean(local)  # [1, 1, 1, R] uint32: slot j's proposal in word j
                if stop == f"sweep{sweep}":
                    return tid
                guesses = [ttnn.reshape(ttnn.slice(tid, [0, 0, 0, 1], [1, 1, 1, k]), [1, k - 1])]
                continue
            tid = self._argmax(local)  # [1, 1, R, 1] uint32: slot j's proposal
            if stop == f"sweep{sweep}":
                return tid
            # The next sweep's tokens for slots 2 .. k: this sweep's drafts of slots 1 .. k - 1.
            guesses = [ttnn.reshape(ttnn.slice(tid, [0, 0, j, 0], [1, 1, j + 1, 1]), [1, 1]) for j in range(1, k)]
        if DFLY2_LEAN_ARGMAX:
            drafts = ttnn.reshape(ttnn.slice(tid, [0, 0, 0, 1], [1, 1, 1, r]), [1, 1, k])
            last = ttnn.reshape(ttnn.slice(tid, [0, 0, 0, k], [1, 1, 1, r]), [1, 1, 1])
        else:
            drafts = ttnn.reshape(ttnn.slice(tid, [0, 0, 1, 0], [1, 1, r, 1]), [1, 1, k])
            last = ttnn.reshape(ttnn.slice(tid, [0, 0, k, 0], [1, 1, r, 1]), [1, 1, 1])
        if self.block > k:
            drafts = ttnn.concat([drafts] + [last] * (self.block - k), dim=-1)
        ttnn.copy(ttnn.to_memory_config(drafts, ttnn.DRAM_MEMORY_CONFIG), self.out["ids"])
        return self.out["ids"]

    def _head_argmax(self, x):
        """The greedy token of ``head(x)`` (``x`` [1, 1, 1, D]) as uint32 ROW_MAJOR [1, 1]: see :class:`HeadArgmax`."""
        if self.head_dec is not None:
            local = _rows(self.head_dec(_decode_activation(self.head_dec, x)))  # [1, 1, 1, V / tp]
        else:
            local = self.lm_head.linear(x)  # [1, 1, 1, V / tp]
        if self.head_tp == 1:
            return ttnn.reshape(ttnn.argmax(ttnn.to_layout(local, ttnn.ROW_MAJOR_LAYOUT)), [1, 1])
        if not hasattr(self, "_argmax"):
            self._argmax = HeadArgmax(self.device, self.vocab_local)
        return self._argmax(local)

    def _narrow_rms(self, x, gamma):
        """RMSNorm of a few TILE rows of a narrow width (the correction's 1280 / 512 latents): one ttnn.rms_norm."""
        if not DFLY2_SHARDED_NORM:
            return _rms(x, gamma, self.eps)
        return ttnn.rms_norm(x, epsilon=self.eps, weight=gamma, compute_kernel_config=_HIFI4)

    def _row_norm(self, x, gamma):
        """RMSNorm of ROW_MAJOR rows ``[1, 1, n, D]`` (``gamma`` the TILE ``[1, 1, 1, D]`` gain) by sharded_rmsnorm on a
        width-sharded copy of the row (n == 1) -> ROW_MAJOR ``[1, 1, n, D]`` in DRAM."""
        d = x.shape[-1]
        cores = 8
        cfg = ttnn.create_sharded_memory_config(
            shape=(x.shape[-2], d // cores),
            core_grid=ttnn.CoreGrid(y=1, x=cores),
            strategy=ttnn.ShardStrategy.WIDTH,
            orientation=ttnn.ShardOrientation.ROW_MAJOR,
            use_height_and_width_as_shard_shape=True,
        )
        xs = ttnn.to_memory_config(x, cfg)
        out = ttnn.experimental.deepseek.sharded_rmsnorm(
            xs, gamma, epsilon=self.eps, memory_config=ttnn.DRAM_MEMORY_CONFIG, output_layout=ttnn.ROW_MAJOR_LAYOUT
        )
        ttnn.deallocate(xs)
        return out

    def _local_heads(self, x):
        """This rank's ``local_heads`` columns of a replicated ``[1, 1, 1, H]`` row."""
        if not hasattr(self, "_head_pick"):
            tp, lh, h = self.tp, self.local_heads, self.config.num_attention_heads
            pick = torch.zeros(tp, 1, h, lh)
            for r in range(tp):
                pick[r, 0, r * lh : (r + 1) * lh] = torch.eye(lh)
            self._head_pick = ttnn.from_torch(
                pick,
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=self.device,
                mesh_mapper=ttnn.ShardTensorToMesh(self.device, dim=0) if tp > 1 else None,
            )
        return ttnn.matmul(x, self._head_pick, compute_kernel_config=_HIFI4)

    def _cand_cols(self, n):
        cache = self.__dict__.setdefault("_arange", {})
        if n not in cache:
            cache[n] = ttnn.from_torch(
                torch.arange(n, dtype=torch.float32).reshape(1, 1, 1, n),
                dtype=ttnn.float32,
                layout=ttnn.TILE_LAYOUT,
                device=self.device,
                mesh_mapper=self._replicate,
            )
        return cache[n]
