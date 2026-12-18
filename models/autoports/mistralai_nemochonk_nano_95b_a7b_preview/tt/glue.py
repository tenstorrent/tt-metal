"""Model-level glue on ttnn ops (prefill path): embedding, 3-stream wide residual, RMSNorms, dense FFN, readout,
LM head. TP=4: activations replicated, FFN weights split, partials all-reduced. Math: ARCH.md §1, §4.

Residual streams are kept fp32 (the reference keeps fp32; the GPU deployment keeps bf16).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch

import ttnn

from . import ckpt
from .common import TP, all_reduce, cached, compute_cfg, replicate, shard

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


def norm_weight(mesh, name: str):
    w = ckpt.vec(name).reshape(1, 1, -1, 32)  # rms_norm takes a ROW_MAJOR [1,1,D/32,32] gamma
    return replicate(mesh, w, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)


def clamped_relu2(x):
    """relu(16*tanh(x/16))^2, computed in the input dtype."""
    t = ttnn.tanh(ttnn.multiply(x, 1.0 / 16.0), fast_and_approximate_mode=False)
    t = ttnn.relu(ttnn.multiply(t, 16.0))
    return ttnn.multiply(t, t)


class Streams:
    """The 3 residual streams of a [T, D] activation, fp32, replicated on every chip."""

    def __init__(self, xs):
        self.xs = list(xs)

    @classmethod
    def from_embedding(cls, emb):
        e = ttnn.typecast(emb, ttnn.float32)
        return cls([e, ttnn.clone(e), ttnn.clone(e)])

    def read(self, f, norm_w, out_dtype=ttnn.bfloat16):
        a = ttnn.multiply(self.xs[0], f[0])
        a = ttnn.add(a, ttnn.multiply(self.xs[1], f[1]))
        a = ttnn.add(a, ttnn.multiply(self.xs[2], f[2]))
        h = ttnn.rms_norm(a, epsilon=ckpt.EPS, weight=norm_w, compute_kernel_config=compute_cfg("hifi4"))
        ttnn.deallocate(a)
        return ttnn.typecast(h, out_dtype) if h.dtype != out_dtype else h

    def write(self, w: Write, u):
        u32 = ttnn.typecast(u, ttnn.float32) if u.dtype != ttnn.float32 else u
        new = []
        for s in range(3):
            x = ttnn.add(ttnn.multiply(self.xs[s], w.ret[s]), ttnn.multiply(u32, w.wr[s]))
            ttnn.deallocate(self.xs[s])
            new.append(x)
        self.xs = new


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
        h = ttnn.linear(g, self.w1, compute_kernel_config=self.cc, dtype=ttnn.bfloat16)
        a = clamped_relu2(h)
        ttnn.deallocate(h)
        z = ttnn.linear(a, self.w2, compute_kernel_config=self.cc, dtype=ttnn.bfloat16)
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
