# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""B2-EMBHEAD: the first and last parts of one decode step on ONE chip of the TP4 design (stock ttnn ops + greedy_tail).

(A) ``TokenEmbedding``: token ids (device, uint32) -> replicated table lookup -> the 4 hyper-connection streams
    ``[1,4,32,2048]`` (stream-major, the layout of ``hc_stock``).
(B) ``FinalHead``: final hyper-connection mixer (read without injection; its ``hc_norm`` group RMSNorm IS the model's final
    norm: the HF text model has NO separate ``model.norm``) -> vocab-parallel LM head ``[2048 -> vocab/4]`` on the
    multi-core DRAM-sharded pipeline -> per-chip greedy candidates (``fused/greedy_tail``).
    CANDIDATE TENSOR FORMAT (one chip, handed to the model's ring all_gather): fp32 ROW_MAJOR ``[1,1,32,16]``, row u =
    user u = ``[bf16 max logit (exact in fp32) | LOCAL column id (fp32, < 62080) | 14 zeros]`` (64 bytes, the DRAM grain).
    The ring gather of dim 3 gives ``[1,1,32,64]``; ``greedy_tail.resolve`` (constants: ``ResolveConstants``) returns the
    fp32 TILE token row ``[1,1,1,32]`` = global ids; ``tokens_from_row`` / ``TokenEmbedding.from_token_row`` feed the next step.
Shapes come from ``Qwen4Config``/``PerChip`` (vocab/4 = 62080 columns, hidden 2048, 4 streams).
"""

from __future__ import annotations

import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.ttnn.hc_stock import DTYPES, HCOpts, HCStock, dm, prepare_from
from models.demos.blackhole.qwen4_35b_a3b.ttnn.hcdense_consts import BRANCHES, CFG, HIDDEN, PC, RESIDUAL_SHAPE, ROWS

TP = 4
VOCAB = CFG.vocab_size
VOCAB_PER_CHIP = PC.vocab_per_chip  # 62080 = 1940 tiles
LM_HEAD_NAME = "lm_head.weight"
EMBEDDING_NAME = "model.language_model.embed_tokens.weight"

# hc_stock options of the final mixer: P0 = stock chain as main (hcdense b2 hc_final.jsonl mixer_p0), P1 = best stock (mixer_p1)
MIXER_P0 = HCOpts(inject=False, up_nc=8)
MIXER_P1 = HCOpts(
    inject=False,
    up_nc=8,
    wdtype="bf8",
    down_out_fp32=False,
    mid_l1=True,
    readers=3,
    gamma_bf16=True,
    norm_sharded=True,
)


def _ids_host(ids: torch.Tensor, rows: int = ROWS) -> torch.Tensor:
    if ids.shape != (rows,):
        raise ValueError(f"expected {rows} token ids, got {tuple(ids.shape)}")
    return ids.to(torch.int32)


class TokenEmbedding:
    """Replicated ``[vocab, hidden]`` bf16 ROW_MAJOR table (1.0 GB/chip) + ``ttnn.embedding``.

    ``ids4`` (uint32 ROW_MAJOR ``[4, 32]``, the 32 ids repeated per stream) gives the residual straight from one lookup
    (``[4,32,2048]`` is the ``[1,4,32,2048]`` stream-major tile layout); ``ids`` (``[1,1,32]``) + ``repeat`` is the
    two-op alternative."""

    def __init__(self, dev, table: torch.Tensor):
        if tuple(table.shape) != (VOCAB, HIDDEN) or table.dtype != torch.bfloat16:
            raise ValueError(
                f"embedding table must be bf16 ({VOCAB}, {HIDDEN}), got {table.dtype} {tuple(table.shape)}"
            )
        self.dev = dev
        self.table = ttnn.from_torch(
            table, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )

    # ---- id tensors (persistent device buffers the host or the token row feeder overwrites) -------------------------
    def alloc_ids(self, streams: int = BRANCHES):
        shape = (streams, ROWS) if streams > 1 else (1, 1, ROWS)
        return ttnn.from_torch(
            torch.zeros(shape, dtype=torch.int32),
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=self.dev,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

    @staticmethod
    def host_ids(ids: torch.Tensor, streams: int = BRANCHES):
        """Host tensor for ``ttnn.copy_host_to_device_tensor`` into ``alloc_ids(streams)``."""
        t = _ids_host(ids)
        t = t.reshape(1, ROWS).expand(streams, ROWS).contiguous() if streams > 1 else t.reshape(1, 1, ROWS)
        return ttnn.from_torch(t, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT)

    # ---- lookups -----------------------------------------------------------------------------------------------------
    def residual(self, ids4, memory_config=ttnn.DRAM_MEMORY_CONFIG):
        """ids4 uint32 RM [4,32] -> R [1,4,32,2048] bf16 TILE (1 program)."""
        out = ttnn.embedding(
            ids4, self.table, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, memory_config=memory_config
        )
        return ttnn.reshape(out, RESIDUAL_SHAPE)

    def residual_repeat(self, ids, memory_config=ttnn.DRAM_MEMORY_CONFIG):
        """ids uint32 RM [1,1,32] -> embedding -> repeat x4 streams (2 programs)."""
        out = ttnn.embedding(ids, self.table, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, memory_config=memory_config)
        row = ttnn.reshape(out, (1, 1, ROWS, HIDDEN))
        rep = ttnn.repeat(row, (1, BRANCHES, 1, 1), memory_config=memory_config)
        ttnn.deallocate(out)
        return rep

    def lookup(self, ids, memory_config=ttnn.DRAM_MEMORY_CONFIG):
        """ids uint32 RM [1,1,32] -> hidden rows [1,1,32,2048] (no stream expansion; e.g. PLE / MTP input)."""
        out = ttnn.embedding(ids, self.table, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, memory_config=memory_config)
        return ttnn.reshape(out, (1, 1, ROWS, HIDDEN))

    def from_token_row(self, token_row, variant: str = "repeat"):
        """The resolve output (fp32 TILE [1,1,1,32], lane u = id of user u) -> R [1,4,32,2048]."""
        ids4 = tokens_from_row(token_row, streams=BRANCHES, variant=variant)
        out = self.residual(ids4)
        ttnn.deallocate(ids4)
        return out


def tokens_from_row(token_row, *, streams: int = 1, variant: str = "repeat"):
    """fp32 TILE token row [1,1,1,32] -> uint32 ROW_MAJOR ids: [1,1,32] (streams == 1) or [streams,32] (ids repeated).

    typecast (fp32 -> uint32 is exact below 2^24) + to_layout (+ reshape + repeat/concat for several streams)."""
    u = ttnn.typecast(token_row, ttnn.uint32)
    rm = ttnn.to_layout(u, ttnn.ROW_MAJOR_LAYOUT)
    ttnn.deallocate(u)
    if streams == 1:
        out = ttnn.reshape(rm, (1, 1, ROWS))
        return out
    row = ttnn.reshape(rm, (1, ROWS))
    if variant == "concat":
        out = ttnn.concat([row] * streams, dim=0)
    else:
        out = ttnn.repeat(row, (streams, 1))
    ttnn.deallocate(rm)
    return out


# --------------------------------------------------------------------------------------------------------------------
def embedding_table(ck) -> torch.Tensor:
    """The full ``[vocab, hidden]`` bf16 table in ANONYMOUS memory. ``ck.tensor`` is a zero-copy view of the mmap'd safetensors
    file; ``ttnn.from_torch`` on that view spends minutes in the kernel (pinning file-backed pages) where a clone takes 0.07 s.
    """
    return ck.tensor(EMBEDDING_NAME).clone()


def lm_head_shard(ck, shard: int, tp: int = TP) -> torch.Tensor:
    """Vocab shard ``shard`` of ``lm_head.weight`` as the matmul weight ``[hidden, vocab/tp]`` (bf16, reads only that slice)."""
    per = CFG.per_chip(tp).vocab_per_chip
    return ck.tensor_slice(LM_HEAD_NAME, slice(shard * per, (shard + 1) * per)).t().contiguous()


class FinalHead:
    """Final mixer + one chip's vocab-parallel LM head. ``logits(R)`` -> bf16 TILE ``[1,1,32,62080]`` (L1 width-sharded
    when ``out_l1`` else DRAM); ``candidates(logits)`` -> the packed rows above."""

    def __init__(
        self,
        dev,
        mixer_weights,
        lm_w: torch.Tensor,
        *,
        mixer_opts: HCOpts = MIXER_P0,
        lm_dtype: str = "bf8",
        lm_readers: int = 3,
        lm_nc: int = 32,
        out_l1: bool = True,
    ):
        self.dev, self.lm_dtype, self.out_l1 = dev, lm_dtype, out_l1
        k, n = lm_w.shape
        if (k, n) != (HIDDEN, VOCAB_PER_CHIP):
            raise ValueError(f"LM head shard must be ({HIDDEN}, {VOCAB_PER_CHIP}), got {(k, n)}")
        self.mixer = HCStock(dev, prepare_from(mixer_weights), mixer_opts) if mixer_weights is not None else None
        dt = DTYPES[lm_dtype]
        fid = dm.dense_math_fidelity_name(dt)  # HiFi4 / HiFi2 / LoFi for bf16 / bf8 / bf4, fp32 accumulate
        self.ckc = ttnn.init_device_compute_kernel_config(
            dev.arch(),
            math_fidelity=getattr(ttnn.MathFidelity, fid),
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=False,
        )
        self.w = ttnn.from_torch(
            lm_w.reshape(1, 1, k, n),
            dtype=dt,
            layout=ttnn.TILE_LAYOUT,
            device=dev,
            memory_config=dm.dram_sharded_weight_memory_config(dev, k, n),
        )
        self.act_mc, pc = dm.dram_sharded_matmul_configs(dev, k, n, num_cores=lm_nc)
        self.pc = ttnn.MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig(
            in0_block_w=pc.in0_block_w,
            per_core_M=1,
            per_core_N=pc.per_core_N,
            fused_activation=None,
            num_workers_per_dram_bank=lm_readers,
            use_multicore_pipeline=True,
        )
        self.out_mc = ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG if out_l1 else ttnn.DRAM_MEMORY_CONFIG
        self.fid = fid

    def hidden(self, R):
        """R [1,4,32,2048] -> mixed hidden [1,1,32,2048] (mixer chain)."""
        block, _ = self.mixer.read(R)
        return block

    def head(self, hidden):
        """hidden [1,1,32,2048] bf16 TILE (any interleaved memory) -> logits [1,1,32,62080] bf16 TILE."""
        x = ttnn.to_memory_config(hidden, self.act_mc)
        out = ttnn.linear(
            x,
            self.w,
            program_config=self.pc,
            memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
            dtype=ttnn.bfloat16,
            compute_kernel_config=self.ckc,
        )
        ttnn.deallocate(x)
        if not self.out_l1:
            o2 = ttnn.to_memory_config(out, ttnn.DRAM_MEMORY_CONFIG)
            ttnn.deallocate(out)
            out = o2
        return out

    def logits(self, R):
        h = self.hidden(R)
        out = self.head(h)
        ttnn.deallocate(h)
        return out

    def deallocate(self):
        ttnn.deallocate(self.w)
        if self.mixer is not None:
            self.mixer.deallocate()
