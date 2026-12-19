"""Model-level glue on ttnn ops (prefill path): embedding, 3-stream wide residual, RMSNorms, dense FFN, readout,
LM head. TP=4: activations replicated, FFN weights split, partials all-reduced. Math: ARCH.md §1, §4.

Residual streams are kept fp32 (the reference keeps fp32; the GPU deployment keeps bf16). The residual reads and
writes run as fused kernels (residual.py, RESIDUAL.md); NEMO_RESID=ttnn selects the op-by-op path.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch

import ttnn

from . import ckpt
from .common import TP, all_reduce, cached, compute_cfg, replicate, shard
from .residual import Norm, Streams  # noqa: F401  (Streams: the 3-stream wide residual, fused kernels)

D = ckpt.D


def _sig(x: torch.Tensor) -> torch.Tensor:
    return torch.sigmoid(x.float())


@dataclass
class Read:
    """Wide-residual read factors sigmoid(r_s) and the RMSNorm weight that follows it."""

    f: tuple  # 3 python floats
    norm_w: object  # ttnn tensor [1,1,32? ,D] or row-major weight for rms_norm


@dataclass
class Write:
    ret: tuple  # 1 - 0.1*sigmoid(-ret_logit)
    wr: tuple  # 2*sigmoid(write_logit)


def read_factors(name: str) -> tuple:
    return tuple(float(v) for v in _sig(ckpt.vec(name)))


def write_factors(prefix: str) -> Write:
    wl = ckpt.vec(prefix + "writer.write_logit")
    rl = ckpt.vec(prefix + "writer.discount.retention_logit")
    ret = 1.0 - ckpt.MAX_FORGET * torch.sigmoid(-rl)
    wr = 2.0 * torch.sigmoid(wl)
    return Write(tuple(float(v) for v in ret), tuple(float(v) for v in wr))


def norm_weight(mesh, name: str) -> Norm:
    """The RMSNorm weight in both layouts: .rm (ttnn.rms_norm ROW_MAJOR [1,1,D/32,32] bf16), .tiles (fused kernels)."""
    return Norm(mesh, name)


def pinned_linear(x, wt, cc, dtype=ttnn.bfloat16):
    """ttnn.linear with a program config whose K blocking (in0_block_w) depends on K only, not on T, so a token's
    result does not depend on the other tokens of the call (NEMOCHONK_PREFILL_ROWINV; same shapes as moe.prefill.mm_cfg:
    1D over all cores for N <= 320 tiles' width, else 2D)."""
    from .common import _ROWINV

    if not _ROWINV:
        return ttnn.linear(x, wt, compute_kernel_config=cc, dtype=dtype)
    mesh = x.device()
    T, K, N = x.shape[-2], x.shape[-1], wt.shape[-1]
    g = mesh.compute_with_storage_grid_size()
    m, k, n = T // 32, K // 32, N // 32
    bw = max(b for b in (1, 2, 3, 4, 6, 8) if k % b == 0)

    def sub(ob, pn):
        sw = max(d for d in range(1, 5) if pn % d == 0)
        sh = max(d for d in range(1, 5) if ob % d == 0 and d * sw <= 4)
        return sh, sw

    if N <= 320:
        pm = -(-m // (g.x * g.y))
        ob = min(4, pm)
        pm = -(-pm // ob) * ob
        sh, sw = sub(ob, n)
        pc = ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
            compute_with_storage_grid_size=(g.x, g.y), in0_block_w=bw, out_subblock_h=sh, out_subblock_w=sw,
            out_block_h=ob, out_block_w=n, per_core_M=pm, per_core_N=n, fuse_batch=True, fused_activation=None,
            mcast_in0=False)
    else:
        nx = min(g.x, n)
        pn = -(-n // nx)
        pm = -(-m // g.y)
        ob = min(4, pm)
        pm = -(-pm // ob) * ob
        sh, sw = sub(ob, pn)
        pc = ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
            compute_with_storage_grid_size=(nx, g.y), in0_block_w=bw, out_subblock_h=sh, out_subblock_w=sw,
            per_core_M=pm, per_core_N=pn, transpose_mcast=False, fused_activation=None, out_block_h=ob,
            out_block_w=pn)
    return ttnn.linear(x, wt, compute_kernel_config=cc, dtype=dtype, program_config=pc)


def clamped_relu2(x):
    """relu(16*tanh(x/16))^2, computed in the input dtype."""
    t = ttnn.tanh(ttnn.multiply(x, 1.0 / 16.0), fast_and_approximate_mode=False)
    t = ttnn.relu(ttnn.multiply(t, 16.0))
    return ttnn.multiply(t, t)


class DenseFFN:
    """z = W2 clamped_relu2(W1 g); W1 column-split, W2 row-split over the 4 chips; returns the per-chip partial."""

    def __init__(self, mesh, block: ckpt.Block, dtype=ttnn.bfloat8_b):
        p = f"layers.{block.ffn_sub}.ffn.ffn."
        sm = lambda d: ttnn.ShardTensorToMesh(mesh, dim=d)
        # [1,1,3072,12288] column-split and [1,1,12288,3072] row-split
        self.w1 = cached(mesh, f"glue/ffn{block.idx}_w1", lambda: ckpt.linear(p + "w1").t()[None, None].contiguous(), sm(3), dtype)
        self.w2 = cached(mesh, f"glue/ffn{block.idx}_w2", lambda: ckpt.linear(p + "w2").t()[None, None].contiguous(), sm(2), dtype)
        self.cc = compute_cfg("hifi2")

    def __call__(self, g):
        h = pinned_linear(g, self.w1, self.cc)
        a = clamped_relu2(h)
        ttnn.deallocate(h)
        z = pinned_linear(a, self.w2, self.cc)
        ttnn.deallocate(a)
        return z


class Embedding:
    def __init__(self, mesh):
        self.w = cached(mesh, "glue/embed", lambda: ckpt.raw("tok_embeddings.weight")[None, None],
                        ttnn.ReplicateTensorToMesh(mesh), ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)

    def __call__(self, ids):
        """ids: ttnn uint32 [1, T] row-major, replicated -> [1,1,T,D] bf16 tile."""
        e = ttnn.embedding(ids, self.w, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16)
        return ttnn.reshape(e, (1, 1, e.shape[-2], D))


class LMHead:
    """Final readout + RMSNorm + vocab-split LM head (65536 rows per chip), fp32 logits."""

    def __init__(self, mesh, dtype=ttnn.bfloat8_b):
        self.f = read_factors("wide_residual_readout.read_logit")
        self.norm = norm_weight(mesh, "norm.weight")
        self.w = cached(mesh, f"glue/lm_head_{dtype}".replace(".", "_"),
                        lambda: ckpt.raw("output.weight").float().t()[None, None].contiguous(),
                        ttnn.ShardTensorToMesh(mesh, dim=3), dtype)  # [1,1,D,V], vocab-split
        self.cc = compute_cfg("hifi4")

    def __call__(self, streams: Streams, last_row_only=True):
        h = streams.read(self.f, self.norm, out_dtype=ttnn.bfloat16)
        return ttnn.linear(h, self.w, compute_kernel_config=self.cc, dtype=ttnn.float32)
