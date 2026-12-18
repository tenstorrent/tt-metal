"""Decode path of gemma-4-12B-it on p300 (1x2, TP=2).

Per layer: P1 (fused: qkv projection, q/k/v head norms, rope; writes q/k/v per user) -> stock paged_update_cache
(k, v) -> stock paged SDPA decode -> stock nlp_concat_heads_decode (into a fixed buffer) -> P4 (fused: o projection,
all-reduce, post-attn norm + residual, gate/up, gelu, down, all-reduce, post-ff norm + residual, layer scalar).
Why the stock ops (REPORT.md): the paged cache write is a read-modify-write of bfp8 tiles and the SDPA is a
separate multi-core flash-decode; both are v1 stand-ins to be fused into the layer program.

Activations between programs: residual x fp32 and its bf16 copy, [TH, 3840] in [TH, 32] tiles (TH = tile height
of the batch bucket), ping-pong buffers in DRAM.
"""
from dataclasses import dataclass

import torch

import ttnn

from .fused import post_attn as p4
from .fused import pre_attn as p1
from .model_config import Gemma4Config

SDPA_GRID = None


def tiny_tensor(mesh, rows, cols, dtype, th, value=None):
    t = torch.zeros(th, cols) if value is None else value
    return ttnn.from_torch(
        t,
        dtype=dtype,
        layout=ttnn.TILE_LAYOUT,
        tile=ttnn.Tile([th, 32]),
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )


@dataclass
class Bucket:
    """Per batch-bucket device buffers shared by all layers."""

    B: int
    th: int
    xf: list  # 2 x fp32 [th, 3840]
    xb: list  # 2 x bf16 [th, 3840]
    qkv: dict  # "sliding"/"global" -> (q, k, v) sharded
    attn: dict  # "sliding"/"global" -> concat-heads output [1, 1, B, 8*hd] (fixed buffer read by P4)
    pos: ttnn.Tensor  # int32 [B]


def make_bucket(mesh, cfg: Gemma4Config, B, th):
    xf = [tiny_tensor(mesh, th, 3840, ttnn.float32, th) for _ in range(2)]
    xb = [tiny_tensor(mesh, th, 3840, ttnn.bfloat16, th) for _ in range(2)]
    qkv = {
        "sliding": p1.qkv_out_tensors(mesh, B, 8, cfg.s_kv_heads // cfg.tp, cfg.s_head_dim),
        "global": p1.qkv_out_tensors(mesh, B, 8, 1, cfg.g_head_dim),
    }
    attn = {}
    for kind, hd in (("sliding", cfg.s_head_dim), ("global", cfg.g_head_dim)):
        attn[kind] = concat_out_tensor(mesh, B, 8, hd)
    pos = ttnn.from_torch(
        torch.zeros(B, dtype=torch.int32),
        dtype=ttnn.int32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )
    return Bucket(B, th, xf, xb, qkv, attn, pos)


def concat_out_tensor(mesh, B, nh, hd):
    """Output of nlp_concat_heads_decode, as the op lays it out: [1, 1, 32, nh*hd] width-sharded, one head per
    core on the row-major prefix of the grid. Allocated once so the P4 program can name its address."""
    grid = ttnn.num_cores_to_corerangeset(nh, mesh.compute_with_storage_grid_size(), row_wise=True)
    mem = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(grid, [32, hd], ttnn.ShardOrientation.ROW_MAJOR),
    )
    return ttnn.from_torch(
        torch.zeros(1, 1, 32, nh * hd),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=mesh,
        memory_config=mem,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )


def sdpa_ck():
    return ttnn.WormholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=False
    )


class DecodeLayer:
    def __init__(self, mesh, cfg: Gemma4Config, i, lw=None, wdtype=ttnn.bfloat8_b):
        from . import weights

        self.mesh, self.cfg, self.i = mesh, cfg, i
        self.glob = cfg.is_global(i)
        self.kind = "global" if self.glob else "sliding"
        lw = lw or [weights.layer_weights(i, cfg, c) for c in range(cfg.tp)]
        self.pre = p1.PreAttnWeights(mesh, lw, cfg, i, wdtype)
        self.post = p4.PostAttnWeights(mesh, lw, cfg, i, wdtype)
        self.progs = {}

    def build(self, bk: Bucket, rope, ready_sem, parity):
        """Programs for this layer in bucket bk; reads x[parity], writes x[1 - parity]."""
        key = (bk.B, bk.th, parity)
        if key in self.progs:
            return self.progs[key]
        q, k, v = bk.qkv[self.kind]
        pr1 = p1.build_program(self.mesh, self.pre, bk.xb[parity], rope, bk.pos, q, k, v, bk.B, bk.th)
        io1 = [bk.xb[parity], rope, bk.pos, q, k, v, self.pre.w, self.pre.gam(bk.th)]
        attn = bk.attn[self.kind]
        xres, xo, xob = bk.xf[parity], bk.xf[1 - parity], bk.xb[1 - parity]
        pr4 = p4.build_program(self.mesh, self.post, attn, xres, xo, xob, bk.B, ready_sem, th=bk.th)
        io4 = [attn, xres, xo, xob, self.post.w["o"], self.post.w["gu"], self.post.w["d"], self.post.gam(bk.th)]
        self.progs[key] = (pr1, io1, pr4, io4)
        return self.progs[key]

    def forward(self, bk: Bucket, rope, ready_sem, parity, k_cache, v_cache, page_table):
        pr1, io1, pr4, io4 = self.build(bk, rope, ready_sem, parity)
        q, k, v = bk.qkv[self.kind]
        ttnn.generic_op(io1, pr1)
        ttnn.experimental.paged_update_cache(k_cache, k, update_idxs_tensor=bk.pos, page_table=page_table)
        ttnn.experimental.paged_update_cache(v_cache, v, update_idxs_tensor=bk.pos, page_table=page_table)
        grid = self.mesh.compute_with_storage_grid_size()
        y = ttnn.transformer.paged_scaled_dot_product_attention_decode(
            q,
            k_cache,
            v_cache,
            page_table,
            cur_pos_tensor=bk.pos,
            scale=1.0,
            sliding_window_size=None if self.glob else self.cfg.window,
            program_config=ttnn.SDPAProgramConfig(
                compute_with_storage_grid_size=(grid.x, grid.y),
                q_chunk_size=32,
                k_chunk_size=256 if self.glob else 128,
                exp_approx_mode=False,
            ),
            compute_kernel_config=sdpa_ck(),
            memory_config=ttnn.L1_MEMORY_CONFIG,  # GQA decode SDPA has no sharded output
        )
        ys = ttnn.to_memory_config(y, q.memory_config())
        ttnn.deallocate(y)
        ttnn.experimental.nlp_concat_heads_decode(ys, num_heads=8, output_tensor=bk.attn[self.kind])
        ttnn.deallocate(ys)
        ttnn.generic_op(io4, pr4)
